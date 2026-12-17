"""Unit and WebSocket protocol integration tests for ple-forge."""

from __future__ import annotations

import asyncio
import base64
import json
import pathlib
import re
import subprocess
import sys
import types
import zipfile

import pytest
import websockets
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import harness_utils as hu
import serve
import taskbridge


class FakeObj:
  """Minimal attribute container mimicking streamed OpenAI SDK delta objects."""

  def __init__(self, **kwargs):
    extra = kwargs.pop("model_extra", None)
    for k, v in kwargs.items():
      setattr(self, k, v)
    if extra is not None:
      self.model_extra = extra


class FakeStream:
  """Async iterator over prebuilt stream chunks."""

  def __init__(self, chunks):
    self._chunks = list(chunks)

  def __aiter__(self):
    self._it = iter(self._chunks)
    return self

  async def __anext__(self):
    try:
      return next(self._it)
    except StopIteration as exc:
      raise StopAsyncIteration from exc


def make_chunk(
    content=None,
    finish_reason=None,
    tool_calls=None,
    usage=None,
    extra=None,
):
  delta = FakeObj(
      content=content,
      tool_calls=tool_calls,
      reasoning_content=None,
      reasoning=None,
      model_extra=extra or {},
  )
  choice = FakeObj(delta=delta, finish_reason=finish_reason)
  return FakeObj(choices=[choice], usage=usage)


def make_tool_call_delta(index, call_id, name, arguments):
  fn = FakeObj(name=name, arguments=arguments, model_extra={})
  return FakeObj(index=index, id=call_id, function=fn, model_extra={})


def test_submission_yaml_validates_against_kit_rules():
  spec_path = ROOT / "submission.yaml"
  raw = spec_path.read_bytes()
  assert len(raw) <= 16 * 1024
  data = yaml.safe_load(raw.decode("utf-8"))
  assert set(data) <= {
      "name",
      "model_api",
      "model_base_url",
      "install",
      "serve",
      "env",
  }
  assert re.fullmatch(r"[a-z0-9][a-z0-9-]{1,38}", data["name"])
  assert data["model_api"].startswith("google-cloud/")
  assert "{src}" in data["serve"]
  assert "{src}" in data["install"]
  for k, v in data["env"].items():
    assert re.fullmatch(r"[A-Z_][A-Z0-9_]{0,63}", k)
    assert isinstance(v, str), f"env[{k}] must be a quoted string"
  assert "\r\n" not in raw.decode("utf-8")


def test_parse_arguments_and_visible():
  bad = {"arguments": '{"x": NaN}'}
  err = hu.parse_arguments(bad)
  assert isinstance(err, str) and "not valid JSON" in err
  assert bad["arguments"] == "{}"

  good = {"arguments": '{"command": "ls -la"}'}
  parsed = hu.parse_arguments(good)
  assert parsed == {"command": "ls -la"}
  assert json.loads(good["arguments"]) == {"command": "ls -la"}

  assert hu.visible("<think>internal</think>Final answer") == "Final answer"
  assert hu.visible("<thought>Gemma reasoning</thought>OK") == "OK"
  assert hu.visible("<think>unterminated") == ""


def test_reply_accumulates_calls_and_filters_unsigned_thinking():
  r = hu.Reply()
  r.text = "Checking files"
  r.extra = {
      "thinking_blocks": [
          {"type": "thinking", "thinking": "abc", "signature": "sig-1"},
          {"type": "thinking", "thinking": "unsigned"},
      ]
  }
  r.add_call(make_tool_call_delta(0, "c1", "bash", '{"command":'))
  r.add_call(make_tool_call_delta(0, "", "", '"ls"}'))
  msg = r.message()
  assert len(msg["thinking_blocks"]) == 1
  assert msg["thinking_blocks"][0]["signature"] == "sig-1"
  assert msg["tool_calls"][0]["function"]["name"] == "bash"
  assert msg["tool_calls"][0]["function"]["arguments"] == '{"command":"ls"}'


def test_marked_and_strip_images():
  msgs = [
      {"role": "system", "content": "sys"},
      {
          "role": "user",
          "content": [
              {"type": "text", "text": "Look"},
              {
                  "type": "image_url",
                  "image_url": {"url": "data:image/png;base64,AAAA"},
              },
          ],
      },
  ]
  m = hu.marked(msgs, cache_mark=True)
  assert m[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
  assert m[1]["content"][1]["cache_control"] == {"type": "ephemeral"}
  assert hu.message_char_estimate(msgs[1]) < 10_000
  assert hu.strip_images(msgs) is True
  assert all(p["type"] == "text" for p in msgs[1]["content"])


def test_extract_paths_and_audit_command(tmp_path):
  zip_file = tmp_path / "submission.zip"
  with zipfile.ZipFile(zip_file, "w") as z:
    z.writestr("report.md", "# Report\n")
  py_file = tmp_path / "solution.py"
  py_file.write_text("x = 1 + 2\n", encoding="utf-8")
  ifc_file = tmp_path / "model.ifc"
  ifc_file.write_text("ISO-10303-21;\nHEADER;\nENDSEC;\n", encoding="utf-8")
  bad_ifc = tmp_path / "bad.ifc"
  bad_ifc.write_text(
      "ISO-10303-21;\nDATA;\n#20=IfcShapeRepresentation(#11,'Body','SweptSolid',(19));\n",
      encoding="utf-8",
  )
  bad_step = tmp_path / "dangling.ifc"
  bad_step.write_text(
      "ISO-10303-21;\nDATA;\n#1=IFCBUILDING('g',$,'B',$,$,$,#999,$,$,$,$,$);\nENDSEC;\n",
      encoding="utf-8",
  )
  openpyxl = pytest.importorskip("openpyxl")
  tmpl_dir = tmp_path / "templates"
  tmpl_dir.mkdir()
  twb = openpyxl.Workbook()
  tws = twb.active
  tws.title = "Items"
  tws.append(["item_id", "recommended_type"])
  twb.save(tmpl_dir / "study_TEMPLATE.xlsx")
  sub_wb = openpyxl.Workbook()
  sub_ws = sub_wb.active
  sub_ws.title = "Items"
  sub_ws.append(["wrong_col"])
  xlsx_buf = tmp_path / "study.xlsx"
  sub_wb.save(xlsx_buf)
  bad_zip = tmp_path / "bad_schema.zip"
  with zipfile.ZipFile(bad_zip, "w") as z:
    z.write(xlsx_buf, arcname="study.xlsx")
  missing_file = tmp_path / "missing.json"

  found = hu.extract_candidate_paths(
      "Deliver to `/filesystem/task/output/submission.zip` and /app/files/model.ifc."
  )
  assert "/filesystem/task/output/submission.zip" in found
  assert "/app/files/model.ifc" in found

  cmd = hu.build_audit_command([
      str(zip_file),
      str(py_file),
      str(ifc_file),
      str(bad_ifc),
      str(bad_step),
      str(bad_zip),
      str(missing_file),
  ])
  # Extract python3 -c '<script>' payload and execute with sys.executable locally
  prefix = "python3 -c "
  assert cmd.startswith(prefix)
  import shlex

  script = shlex.split(cmd)[2]
  proc = subprocess.run(
      [sys.executable, "-c", script],
      cwd=tmp_path,
      capture_output=True,
      text=True,
      check=True,
  )
  report = json.loads(proc.stdout)
  by_path = {item["path"]: item for item in report["targets"]}
  assert by_path[str(zip_file)]["ok"] is True
  assert by_path[str(py_file)]["ok"] is True
  assert by_path[str(ifc_file)]["ok"] is True
  assert by_path[str(bad_ifc)]["ok"] is False
  assert by_path[str(bad_step)]["ok"] is False
  assert by_path[str(bad_zip)]["ok"] is False
  assert by_path[str(missing_file)]["exists"] is False


@pytest.mark.asyncio
async def test_agent_remedy_adaptations():
  session = types.SimpleNamespace(
      workdir="/app",
      instruction="test",
      limits={},
      mcp_servers=[],
      final_message="",
      time_left=lambda: 3600.0,
      log=lambda msg: asyncio.sleep(0),
      usage=lambda *a, **kw: asyncio.sleep(0),
  )
  agent = serve.Agent(session, client=FakeObj())
  agent.messages = [
      {"role": "system", "content": "sys"},
      {
          "role": "user",
          "content": [
              {"type": "text", "text": "pic"},
              {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
          ],
      },
  ]
  assert await agent.remedy([], "unsupported image_url input") is True
  assert agent.vision_enabled is False

  assert await agent.remedy([], "unknown field reasoning_effort") is True
  assert agent.effort == {}

  assert (
      await agent.remedy([], "unsupported parameter max_completion_tokens")
      is True
  )
  assert agent.token_limit == "max_tokens"

  assert (
      await agent.remedy([], "maximum output tokens is 8192")
      is True
  )
  assert agent.output_ceiling == 8192


@pytest.mark.asyncio
async def test_websocket_protocol_short_task_with_mcp(tmp_path):
  """Runs serve.solve over a real WebSocket using mocked evaluator & model."""
  scripted_turns = [
      # Turn 1: call MCP tool directly
      [
          make_chunk(
              tool_calls=[
                  make_tool_call_delta(0, "tc1", "apps__secret_word", "{}")
              ]
          ),
          make_chunk(finish_reason="tool_calls"),
      ],
      # Turn 2: write /app/mcp.txt
      [
          make_chunk(
              tool_calls=[
                  make_tool_call_delta(
                      0,
                      "tc2",
                      "write_file",
                      json.dumps({"path": "/app/mcp.txt", "content": "MCP-42\n"}),
                  )
              ]
          ),
          make_chunk(finish_reason="tool_calls"),
      ],
      # Turn 3: done
      [
          make_chunk(content="Wrote /app/mcp.txt with MCP-42."),
          make_chunk(finish_reason="stop"),
      ],
  ]
  seen_requests = []

  class ScriptedCompletions:
    async def create(self, **kwargs):
      seen_requests.append(kwargs)
      return FakeStream(scripted_turns.pop(0))

  fake_client = FakeObj(
      chat=FakeObj(completions=ScriptedCompletions()),
      responses=FakeObj(),
  )

  async def solve_with_fake(session):
    return await serve.Agent(session, client=fake_client).run()

  container_fs = {}
  mcp_calls = []

  server = await websockets.serve(
      lambda ws: taskbridge._session(ws, solve_with_fake),
      "127.0.0.1",
      0,
      max_size=taskbridge.MAX_FRAME,
  )
  port = server.sockets[0].getsockname()[1]
  try:
    async with websockets.connect(
        f"ws://127.0.0.1:{port}", max_size=taskbridge.MAX_FRAME
    ) as ws:
      await ws.send(
          json.dumps({
              "type": "task",
              "protocol": 1,
              "session": "test-short",
              "instruction": "Call secret_word and write /app/mcp.txt",
              "workdir": "/app",
              "limits": {"agent_timeout_sec": 420, "exec_timeout_sec": 600},
              "mcp_servers": [{
                  "name": "apps",
                  "url": "http://127.0.0.1:8000/mcp/",
                  "transport": "streamable-http",
              }],
          })
      )
      done_msg = None
      while True:
        msg = json.loads(await ws.recv())
        kind = msg.get("type")
        if kind in ("log", "usage"):
          continue
        if kind == "done":
          done_msg = msg
          break
        if kind == "http":
          req = json.loads(base64.b64decode(msg["body_b64"]).decode())
          method = req.get("method")
          if method == "initialize":
            resp_obj = {
                "jsonrpc": "2.0",
                "id": req["id"],
                "result": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "apps", "version": "1"},
                },
            }
          elif method == "tools/list":
            resp_obj = {
                "jsonrpc": "2.0",
                "id": req["id"],
                "result": {
                    "tools": [{
                        "name": "secret_word",
                        "description": "Returns secret",
                        "inputSchema": {"type": "object", "properties": {}},
                    }]
                },
            }
          elif method == "tools/call":
            mcp_calls.append(req["params"]["name"])
            resp_obj = {
                "jsonrpc": "2.0",
                "id": req["id"],
                "result": {
                    "content": [{"type": "text", "text": "MCP-42"}],
                    "isError": False,
                },
            }
          else:
            resp_obj = {"jsonrpc": "2.0", "id": req.get("id"), "result": {}}
          body_b64 = base64.b64encode(json.dumps(resp_obj).encode()).decode()
          await ws.send(
              json.dumps({
                  "type": "result",
                  "id": msg["id"],
                  "ok": True,
                  "status": 200,
                  "headers": {"Content-Type": "application/json"},
                  "body_b64": body_b64,
                  "truncated": False,
              })
          )
        elif kind == "write_file":
          raw = base64.b64decode(msg["content_b64"])
          container_fs[msg["path"]] = raw
          await ws.send(
              json.dumps({
                  "type": "result",
                  "id": msg["id"],
                  "ok": True,
                  "size": len(raw),
              })
          )
      assert done_msg is not None
      assert "MCP-42" in done_msg["final_message"]
      assert container_fs["/app/mcp.txt"] == b"MCP-42\n"
      assert mcp_calls == ["secret_word"]
      # Short task uses single fast loop (3 LLM calls total)
      assert len(seen_requests) == 3
  finally:
    server.close()
    await server.wait_closed()


@pytest.mark.asyncio
async def test_websocket_protocol_long_task_plan_verify_fix_cycle():
  """Verifies Planner -> Worker -> Audit -> Verifier (gap) -> Fix -> PASS."""
  scripted_turns = [
      # 1. Planner inspect + plan
      [
          make_chunk(content="Plan: write /app/output/report.md and verify."),
          make_chunk(finish_reason="stop"),
      ],
      # 2. Worker writes initial draft
      [
          make_chunk(
              tool_calls=[
                  make_tool_call_delta(
                      0,
                      "w1",
                      "write_file",
                      json.dumps({"path": "/app/output/report.md", "content": "v1"}),
                  )
              ]
          ),
          make_chunk(finish_reason="tool_calls"),
      ],
      # 3. Worker finishes round 0
      [
          make_chunk(content="Delivered /app/output/report.md (v1)."),
          make_chunk(finish_reason="stop"),
      ],
      # 4. Verifier round 1 flags a missing section
      [
          make_chunk(content="1. Missing unit table in /app/output/report.md."),
          make_chunk(finish_reason="stop"),
      ],
      # 5. Worker fixes gap
      [
          make_chunk(
              tool_calls=[
                  make_tool_call_delta(
                      0,
                      "w2",
                      "write_file",
                      json.dumps({
                          "path": "/app/output/report.md",
                          "content": "v2 with unit table",
                      }),
                  )
              ]
          ),
          make_chunk(finish_reason="tool_calls"),
      ],
      # 6. Worker updated summary
      [
          make_chunk(content="Updated /app/output/report.md (v2)."),
          make_chunk(finish_reason="stop"),
      ],
      # 7. Verifier round 2 returns PASS
      [
          make_chunk(content="PASS"),
          make_chunk(finish_reason="stop"),
      ],
  ]

  class ScriptedCompletions:
    async def create(self, **kwargs):
      return FakeStream(scripted_turns.pop(0))

  fake_client = FakeObj(
      chat=FakeObj(completions=ScriptedCompletions()),
      responses=FakeObj(),
  )

  async def solve_with_fake(session):
    return await serve.Agent(session, client=fake_client).run()

  container_fs = {}
  audit_execs = []

  server = await websockets.serve(
      lambda ws: taskbridge._session(ws, solve_with_fake),
      "127.0.0.1",
      0,
      max_size=taskbridge.MAX_FRAME,
  )
  port = server.sockets[0].getsockname()[1]
  try:
    async with websockets.connect(
        f"ws://127.0.0.1:{port}", max_size=taskbridge.MAX_FRAME
    ) as ws:
      await ws.send(
          json.dumps({
              "type": "task",
              "protocol": 1,
              "session": "test-long",
              "instruction": "Deliver /app/output/report.md",
              "workdir": "/app",
              "limits": {"agent_timeout_sec": 21600, "exec_timeout_sec": 600},
              "mcp_servers": [],
          })
      )
      done_msg = None
      while True:
        msg = json.loads(await ws.recv())
        kind = msg.get("type")
        if kind in ("log", "usage"):
          continue
        if kind == "done":
          done_msg = msg
          break
        if kind == "write_file":
          raw = base64.b64decode(msg["content_b64"])
          container_fs[msg["path"]] = raw
          await ws.send(
              json.dumps({
                  "type": "result",
                  "id": msg["id"],
                  "ok": True,
                  "size": len(raw),
              })
          )
        elif kind == "exec":
          audit_execs.append(msg["command"])
          await ws.send(
              json.dumps({
                  "type": "result",
                  "id": msg["id"],
                  "ok": True,
                  "exit_code": 0,
                  "output": '{"targets": []}',
                  "truncated": False,
                  "timed_out": False,
              })
          )
      assert done_msg is not None
      assert "v2" in done_msg["final_message"]
      assert container_fs["/app/output/report.md"] == b"v2 with unit table"
      assert len(audit_execs) == 2
  finally:
    server.close()
    await server.wait_closed()


@pytest.mark.asyncio
async def test_inspect_image_queues_after_tool_messages():
  """Ensures image_url attaches in a user message after all tool replies."""
  png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

  async def fake_read(path):
    return png_bytes

  session = types.SimpleNamespace(
      workdir="/app",
      instruction="Inspect /app/sheet.png",
      limits={"agent_timeout_sec": 300},
      mcp_servers=[],
      final_message="",
      time_left=lambda: 300.0,
      log=lambda msg: asyncio.sleep(0),
      usage=lambda *a, **kw: asyncio.sleep(0),
      read_file=fake_read,
  )
  recorded_messages = []
  turns = [
      [
          make_chunk(
              tool_calls=[
                  make_tool_call_delta(
                      0, "c1", "inspect_image", '{"path": "/app/sheet.png"}'
                  )
              ]
          ),
          make_chunk(finish_reason="tool_calls"),
      ],
      [
          make_chunk(content="Inspected sheet.png."),
          make_chunk(finish_reason="stop"),
      ],
  ]

  class Completions:
    async def create(self, **kwargs):
      recorded_messages.append(json.loads(json.dumps(kwargs["messages"])))
      return FakeStream(turns.pop(0))

  client = FakeObj(chat=FakeObj(completions=Completions()), responses=FakeObj())
  result = await serve.Agent(session, client=client).run()
  assert result == "Inspected sheet.png."
  second_turn_roles = [m["role"] for m in recorded_messages[1]]
  assert second_turn_roles == ["system", "user", "assistant", "tool", "user"]
  assert recorded_messages[1][-1]["content"][1]["type"] == "image_url"


@pytest.mark.asyncio
async def test_websocket_cancel_emits_done():
  """Verifies an evaluator cancel frame triggers a clean done frame."""

  class SlowCompletions:
    async def create(self, **kwargs):
      await asyncio.sleep(10)
      return FakeStream([])

  fake_client = FakeObj(
      chat=FakeObj(completions=SlowCompletions()),
      responses=FakeObj(),
  )

  async def solve_slow(session):
    session.final_message = "Partial deliverable saved."
    return await serve.Agent(session, client=fake_client).run()

  server = await websockets.serve(
      lambda ws: taskbridge._session(ws, solve_slow),
      "127.0.0.1",
      0,
      max_size=taskbridge.MAX_FRAME,
  )
  port = server.sockets[0].getsockname()[1]
  try:
    async with websockets.connect(
        f"ws://127.0.0.1:{port}", max_size=taskbridge.MAX_FRAME
    ) as ws:
      await ws.send(
          json.dumps({
              "type": "task",
              "protocol": 1,
              "session": "test-cancel",
              "instruction": "Do work",
              "workdir": "/app",
              "limits": {"agent_timeout_sec": 300, "exec_timeout_sec": 600},
              "mcp_servers": [],
          })
      )
      await asyncio.sleep(0.15)
      await ws.send(json.dumps({"type": "cancel", "reason": "timeout"}))
      done_msg = None
      while True:
        msg = json.loads(await ws.recv())
        if msg.get("type") == "done":
          done_msg = msg
          break
      assert done_msg is not None
      assert "Partial deliverable saved." in done_msg["final_message"]
  finally:
    server.close()
    await server.wait_closed()

