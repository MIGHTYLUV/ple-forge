# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multi-stage physical-engineering agent harness (`ple-forge`).

Combines:
1. Streaming OpenAI Chat Completions + GPT-6 Responses API transport with
   adaptive HTTP 400 recovery, Claude prompt-cache markers, and context
   compaction.
2. Paged `read_file`, multimodal `inspect_image` (with automatic fallback for
   text-only endpoints), `bash`, `write_file`, `edit_file`, and full task MCP
   discovery (`mcp_find`/`mcp_call` or direct functions).
3. Adaptive execution: fast single-loop execution for short probe tasks, and a
   Planner -> Worker -> Deterministic Deliverable Audit -> Fresh-Context
   Verifier -> Fix loop for long-horizon engineering tasks.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import posixpath
import re
import sys
import types
from typing import Any

import openai

import harness_utils as hu
import taskbridge

MODEL = os.environ.get("MODEL_NAME", "")
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
RESPONSES_MODELS = ("gpt-6",)
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "180000"))
ENABLE_PLAN_VERIFY = (
    os.environ.get("ENABLE_PLAN_VERIFY", "true").lower() == "true"
)
ENABLE_VISION = os.environ.get("ENABLE_VISION", "true").lower() == "true"
MAX_FIX_ROUNDS = int(os.environ.get("MAX_FIX_ROUNDS", "2"))
PLAN_SHARE = float(os.environ.get("PLAN_SHARE", "0.08"))
CHECK_SHARE = float(os.environ.get("CHECK_SHARE", "0.20"))
SHORT_TASK_THRESHOLD_SEC = 900
DIRECT_MCP_CHARS = 40_000
MAX_TOOLS = 128
MAX_IMAGE_BYTES = 5 << 20
KEEP_RECENT_RESULTS = 12
FINISH_MARGIN_SEC = 180
RETRY_WAITS = (5, 15, 30, 60, 120, 180, 300, 300, 300, 300, 300)
MAX_RATE_LIMIT_RETRIES = 7

FAST_SYSTEM = """You are an expert engineer working on a task in a Linux container. Your tools act inside it: bash \
(starts in {workdir}), read_file, inspect_image, write_file and edit_file. The container has no internet access.{mcp}

How to work:
- Read the whole task carefully before acting, and follow path/format rules strictly.
- Compute numbers with python3 in the container rather than by hand, and check units.
- Never leave temporary scratch files inside {workdir} when a task specifies exact deliverable files; use /tmp for scratch work.
- Before finishing, re-open and verify every deliverable.
- You have about {minutes} minutes in total.

When done, reply without calling a tool: summarize what you delivered (exact path of each file) and the key results."""

PLANNER_SYSTEM = """You are a senior principal engineer planning an engineering task in a Linux container with no \
internet access. Use read-only tools (`bash` starting in {workdir}, `read_file`, `inspect_image`, and read-only MCP \
queries if relevant) to inspect ALL task files, templates, supplier catalogues, drawings, and data without creating, \
writing, or generating deliverables or solver scripts yet.

Produce a concise, concrete engineering plan covering:
1. Every required deliverable: exact container path, filename, format, sheet/table schemas verbatim from templates \
and specs, and whether `final_message` is expected.
2. Any task-provided checker, validator, or oracle script in {workdir} (e.g., `oracle_client.py`, `check*.py`, \
`validate*.py`) and its exact CLI usage and budget.
3. Governing codes, standards, specifications, unit systems, and hard constraints from the project files.
4. Exact valid catalogue IDs, material/equipment identifiers, scenario IDs, node/edge schemas, and key numerical \
inputs read directly from the project files (never guess or extrapolate missing values).
5. Step-by-step Python calculation, solver, and numerical verification strategy in /tmp.{mcp}"""

WORKER_SYSTEM = """You are an expert practicing engineer executing a task in a Linux container with no internet access. \
Your tools act inside it (`bash` starts in {workdir}, `read_file`, `inspect_image`, `write_file`, `edit_file`).{mcp}

How to work:
- Follow the engineering plan below, and verify every input directly from source files (PDFs, DXF/IFC, CSV, XLSX, MCP).
- Never hardcode guessed or unverified numbers, dimensions, or IDs. Parse source files and supplier catalogues in \
Python, and assert that every ID/label you write matches the catalogue and template schemas verbatim.
- Put temporary calculation scripts or rendered page images in /tmp, never in deliverable folders or {workdir} unless requested.
- Compute all engineering values, load combinations, capacities, schedules, and geometry/clash checks in Python. \
Double-check units (e.g., ASD vs LRFD, ft vs in, psf vs plf, kips vs lb, SI vs US) and cross-sheet numerical agreement.
- For registers or compliance matrices, include only findings verified by direct calculation or source inspection; do \
not pad with speculative rows.
- For PDFs or CAD drawings, render sheets to PNG in /tmp and inspect key views with `inspect_image` to avoid misreading callouts.
- Generate binary/office formats (docx, xlsx, pdf, ifc, zip) with real Python libraries, then re-open and validate \
that formulas, values (no NaN/Inf/#REF!), cross-references (node/edge IDs), and required text/geometry exist. \
Never alter declared metadata properties (such as GrossFloorArea or summary totals) to mask mismatched geometry or calculations; update the underlying geometry or inputs so declared and measured values match.
- If the task workspace includes an official checker, validator, or oracle script (such as `oracle_client.py`), run it \
on your deliverable early and iterate until schema and constraints pass (respecting any stated call budget).
- You have about {minutes} minutes in total; remaining time appears after tool outputs.

When done, answer without calling a tool: list each deliverable path and summarize the key calculated results."""

VERIFIER_SYSTEM = """You are an independent licensed-engineer reviewer checking deliverables in a Linux container. \
You receive the task instruction, the engineering plan, an automated structural file audit, and the engineer's summary. \
Use read-only inspection (`bash` starting in {workdir}, `read_file`, `inspect_image`, or MCP read tools) without \
creating or modifying deliverables in {workdir}.

Do NOT approve based on file existence or sheet names alone. Check every deliverable deeply against the source files:
1. Exact deliverable path, filename, format, and integrity (no NaN, Infinity, empty sheets, or corrupted archives).
2. If the task workspace provides a checker/validator/oracle script (e.g., `oracle_client.py`) and budget remains, run \
it (or read its latest output) and NEVER return PASS if schema validation or any hard constraint fails.
3. Source-value verification: independently inspect the original project PDFs, DXF/IFC geometry, and catalogues to \
recompute key governing inputs, units, and dimensions, and verify every catalogue/material/node ID is valid verbatim.
4. Hard constraints & cross-sheet agreement: confirm loads, shears, reactions, chords, drifts, clashes, clearances, \
or cost calculations agree across spreadsheets, drawings, PDFs, and narrative tables. Recompute physical properties (such as polygon footprints x storey counts vs declared GFA) directly from the generated geometry rather than trusting metadata attributes.
5. Register/matrix precision: verify every claimed issue or constraint row is backed by real source evidence and remove \
unverified or contradictory rows.

If everything holds after recomputation and any task checker passes, reply with the single word PASS and nothing else.
Otherwise reply with a numbered list of concrete numerical, catalogue, constraint, or format gaps to fix."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so earlier turns will be removed. Write specific notes to \
continue without them: task requirements, file findings, every created/modified deliverable path and state, key \
numbers/decisions so far, and remaining verification or work."""

TOOL_BASH = hu.tool(
    "bash",
    "Run a bash command in the task container and return its exit code and"
    " output. Each call starts a new shell in the working directory.",
    ["command"],
    command={"type": "string"},
    timeout_sec={"type": "integer", "description": "Timeout in seconds (default 120, max 600)."},
)
TOOL_READ = hu.tool(
    "read_file",
    "Read a text file from the task container with line numbers. Use offset and"
    " limit to page through large files.",
    ["path"],
    path={"type": "string"},
    offset={"type": "integer", "description": "1-based starting line (default 1)."},
    limit={"type": "integer", "description": "Maximum lines to return (default 2000)."},
)
TOOL_IMAGE = hu.tool(
    "inspect_image",
    "Inspect a PNG, JPEG, GIF, or WEBP image file (up to 5 MB) visually.",
    ["path"],
    path={"type": "string"},
)
TOOL_WRITE = hu.tool(
    "write_file",
    "Create or overwrite a file in the task container; parent directories are created.",
    ["path", "content"],
    path={"type": "string"},
    content={"type": "string"},
    append={"type": "boolean", "description": "Append instead of overwriting."},
)
TOOL_EDIT = hu.tool(
    "edit_file",
    "Replace exact text in a file. old_text must occur once unless replace_all is true.",
    ["path", "old_text", "new_text"],
    path={"type": "string"},
    old_text={"type": "string"},
    new_text={"type": "string"},
    replace_all={"type": "boolean"},
)
MCP_TOOLS = [
    hu.tool(
        "mcp_find",
        "Show the description and parameters of matching task MCP tools.",
        ["query"],
        query={"type": "string", "description": "Tool name or search keywords."},
    ),
    hu.tool(
        "mcp_call",
        "Run one of the task's MCP tools.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
    ),
]

BASE_TOOLS = [TOOL_BASH, TOOL_READ, TOOL_IMAGE, TOOL_WRITE, TOOL_EDIT]
READ_ONLY_BASE_TOOLS = [TOOL_BASH, TOOL_READ, TOOL_IMAGE]


def build_client() -> openai.AsyncOpenAI:
  """Creates the AsyncOpenAI client from environment configuration."""
  return openai.AsyncOpenAI(
      base_url=os.environ.get("MODEL_BASE_URL"),
      api_key=os.environ.get("MODEL_API_KEY") or "none",
      max_retries=0,
      timeout=900,
  )


def chat_usage(usage: Any) -> Any:
  """Normalizes Responses API usage into Chat Completions usage shape."""
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="ple-forge")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    result = await self.call_tool(name, arguments)
    parts: list[str] = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[: hu.TOOL_RESULT_CHARS])
      elif kind == "resource_link":
        parts.append(json.dumps(item)[: hu.TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Agent:
  """Manages MCP discovery, multi-stage reasoning, tools, and compaction."""

  def __init__(
      self,
      session: taskbridge.Session,
      client: openai.AsyncOpenAI | None = None,
  ):
    self.session = session
    self.client = client or build_client()
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.mcp_tools: list[dict[str, Any]] = []
    self.mcp_prompt = ""
    self.messages: list[dict[str, Any]] = []
    self.prompt_tokens = 0
    self.output_ceiling = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
    self.context_window: int | None = None
    self.max_output = self.output_ceiling
    self.token_limit = "max_completion_tokens"
    self.effort = {"reasoning_effort": EFFORT}
    self.responses = MODEL.lower().startswith(RESPONSES_MODELS)
    self.vision_enabled = ENABLE_VISION
    self.finish_margin = FINISH_MARGIN_SEC
    self._pending_images: list[dict[str, Any]] = []

  async def connect_mcp(self) -> str:
    """Connects to the task's MCP servers and registers their tools."""
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        self.mcp[hu.unique_name(name, self.mcp)] = (server, t)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      self.mcp_prompt = ""
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(BASE_TOOLS) + len(functions) <= MAX_TOOLS
    ):
      self.mcp_tools = functions
      self.mcp_prompt = MCP_DIRECT
      return self.mcp_prompt
    self.mcp_tools = list(MCP_TOOLS)
    servers: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    self.mcp_prompt = MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )
    return self.mcp_prompt

  def tools_for(self, read_only: bool = False) -> list[dict[str, Any]]:
    """Returns tool definitions for worker or read-only roles."""
    base = READ_ONLY_BASE_TOOLS if read_only else BASE_TOOLS
    if not self.vision_enabled:
      base = [t for t in base if t["function"]["name"] != "inspect_image"]
    return list(base) + list(self.mcp_tools)

  async def run(self) -> str:
    """Runs fast single-loop mode on short tasks, or Planner->Worker->Verifier."""
    await self.connect_mcp()
    total = self.session.time_left()
    self.finish_margin = (
        FINISH_MARGIN_SEC
        if total is None
        else min(FINISH_MARGIN_SEC, max(total, 0.0) / 4.0)
    )
    if not ENABLE_PLAN_VERIFY or (
        total is not None and total <= SHORT_TASK_THRESHOLD_SEC
    ):
      minutes = int(total / 60) if total else "unlimited"
      msgs = [
          {
              "role": "system",
              "content": FAST_SYSTEM.format(
                  workdir=self.session.workdir,
                  mcp=self.mcp_prompt,
                  minutes=minutes,
              ),
          },
          {"role": "user", "content": self.session.instruction},
      ]
      return await self.run_loop(
          msgs, self.tools_for(read_only=False), self.finish_margin, final=True
      )

    def until(share: float) -> float:
      return 0.0 if total is None else total * share

    plan_reserve = max(self.finish_margin, until(1.0 - PLAN_SHARE))
    plan_msgs = [
        {
            "role": "system",
            "content": PLANNER_SYSTEM.format(
                workdir=self.session.workdir, mcp=self.mcp_prompt
            ),
        },
        {"role": "user", "content": self.session.instruction},
    ]
    plan = await self.run_loop(
        plan_msgs,
        self.tools_for(read_only=True),
        plan_reserve,
        final=False,
        wrap_note=(
            "Planning time is up. Output your structured engineering plan now."
        ),
    )
    await self.session.log(f"plan: {plan[:800]}")

    worker_reserve = max(self.finish_margin, until(CHECK_SHARE))
    minutes = int(total / 60) if total else "unlimited"
    work_msgs = [
        {
            "role": "system",
            "content": WORKER_SYSTEM.format(
                workdir=self.session.workdir,
                mcp=self.mcp_prompt,
                minutes=minutes,
            ),
        },
        {
            "role": "user",
            "content": f"{self.session.instruction}\n\n## Engineering Plan\n{plan}",
        },
    ]
    summary = await self.run_loop(
        work_msgs,
        self.tools_for(read_only=False),
        worker_reserve,
        final=True,
    )

    for round_idx in range(MAX_FIX_ROUNDS):
      left = self.session.time_left()
      verify_reserve = max(self.finish_margin, until(CHECK_SHARE / 2.0))
      if left is not None and left - verify_reserve < 90:
        break
      audit = await self.deterministic_audit(plan, summary)
      await self.session.log(f"audit[{round_idx + 1}]: {audit[:600]}")
      review_prompt = (
          f"## Task\n{self.session.instruction}\n\n"
          f"## Engineering Plan\n{plan}\n\n"
          f"## Deterministic Deliverable Audit\n{audit}\n\n"
          f"## Engineer Summary\n{summary}"
      )
      verify_msgs = [
          {
              "role": "system",
              "content": VERIFIER_SYSTEM.format(workdir=self.session.workdir),
          },
          {"role": "user", "content": review_prompt},
      ]
      verdict = await self.run_loop(
          verify_msgs,
          self.tools_for(read_only=True),
          verify_reserve,
          final=False,
          wrap_note="Verification time is up. Output PASS or the numbered gaps.",
      )
      await self.session.log(f"verifier[{round_idx + 1}]: {verdict[:800]}")
      if verdict.strip("*_. \r\n\t").upper() in ("", "PASS"):
        break
      left = self.session.time_left()
      if left is not None and left - self.finish_margin < 90:
        break
      work_msgs.append({
          "role": "user",
          "content": (
              "An independent engineering review found these gaps:\n"
              f"{verdict}\n\n"
              "Deterministic file audit:\n"
              f"{audit}\n\n"
              "Fix every gap, re-verify your deliverables, and reply with your"
              " updated summary."
          ),
      })
      summary = (
          await self.run_loop(
              work_msgs,
              self.tools_for(read_only=False),
              self.finish_margin,
              final=True,
          )
          or summary
      )
    return summary or self.session.final_message

  async def deterministic_audit(self, plan: str, summary: str) -> str:
    """Runs a read-only structural deliverable check inside the task container."""
    candidates = hu.extract_candidate_paths(
        self.session.instruction, plan, summary
    )
    cmd = hu.build_audit_command(candidates)
    try:
      result = await self.session.exec(cmd, 60)
      return hu.clip(
          f"exit code {result['exit_code']}\n{result['output'] or '(no output)'}"
      )
    except taskbridge.TaskError as exc:
      return f"audit error: {exc}"

  async def run_loop(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      reserve: float,
      final: bool = False,
      wrap_note: str = "Time is almost up.",
  ) -> str:
    """Executes the streaming tool-calling loop on `messages`."""
    self.messages = messages
    self.prompt_tokens = self.estimate_prompt_tokens()
    nudges, head = 0, ""
    while True:
      left = self.session.time_left()
      if left is not None and left <= reserve:
        return await self.finish(tools, wrap_note, final=final)
      try:
        reply = await self.complete(
            tools, tool_choice="auto", reserve=reserve, head=head if final else None
        )
      except hu.OutOfTime:
        return await self.finish(
            tools, f"{wrap_note} The model is not answering.", final=final
        )
      except hu.CutOff:
        return await self.finish(tools, wrap_note, final=final)

      arguments = [hu.parse_arguments(call) for call in reply.calls.values()]
      if reply.text or reply.calls:
        self.messages.append(reply.message())
      text = hu.visible(head + reply.text)
      if final and text:
        self.session.final_message = text

      if not reply.calls:
        if hu.visible(reply.text) and reply.finish == "length":
          nudges, head = 0, head + reply.text
          self.messages.append({
              "role": "user",
              "content": (
                  f"Your reply was cut off at the {self.max_output}-token"
                  " output limit. Continue where it stopped, and write long"
                  " deliverables to files rather than chat."
              ),
          })
          continue
        if hu.visible(reply.text) or nudges >= 2:
          return text or (self.session.final_message if final else "")
        nudges += 1
        self.messages.append({
            "role": "user",
            "content": "Continue the task; when done, reply with your final answer.",
        })
        continue

      nudges, head = 0, ""
      self._pending_images = []
      for call, args in zip(reply.calls.values(), arguments):
        result = (
            await self.run_tool(call["name"], args)
            if isinstance(args, dict)
            else args
        )
        if reply.finish == "length" and isinstance(args, str):
          result += (
              f" Your reply hit the {self.max_output}-token output limit; write"
              " large files in parts."
          )
        self.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": result}
        )
      left = self.session.time_left()
      if left is not None:
        self.messages[-1]["content"] += f"\n[{int(max(0.0, left - reserve) // 60)} minutes left in phase]"
      if self._pending_images:
        self.messages.append({
            "role": "user",
            "content": self._pending_images,
        })
        self._pending_images = []
      if self.prompt_tokens > self.compact_at():
        await self.compact(tools)

  async def finish(
      self, tools: list[dict[str, Any]], why: str, final: bool = False
  ) -> str:
    """Prompts for a final tool-free answer before the phase or task deadline."""
    self.messages.append({
        "role": "user",
        "content": (
            f"{why} Stop calling tools now and reply with your complete"
            " final answer."
        ),
    })
    left = self.session.time_left()
    reserve = (
        0.0
        if left is None
        else max(0.0, left - max(5.0, taskbridge.time_share(left, 30.0)))
    )
    try:
      text = hu.visible(
          (
              await self.complete(
                  tools, tool_choice="none", reserve=reserve, head="" if final else None
              )
          ).text
      )
    except (hu.CutOff, openai.OpenAIError, hu.OutOfTime):
      text = ""
    if final and text:
      self.session.final_message = text
    return text or (self.session.final_message if final else "")

  async def complete(
      self,
      tools: list[dict[str, Any]],
      tool_choice: str = "auto",
      reserve: float | None = None,
      head: str | None = None,
  ) -> hu.Reply:
    """Streams one model completion with retries and adaptive 400 recovery."""
    reserve = self.finish_margin if reserve is None else reserve
    waits = iter(RETRY_WAITS)
    attempt = 0
    while True:
      status_code = None
      try:
        reply = await self.stream(tools, self.messages, tool_choice, reserve, head)
        if reply.finish is None:
          raise hu.StreamCut("the stream ended without a finish reason")
        await self.record(reply)
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code == 400 and await self.remedy(tools, str(exc)):
          continue
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        status_code = exc.status_code
        failure: Exception = exc
      except hu.StreamBadRequest as exc:
        if await self.remedy(tools, str(exc)):
          continue
        raise
      except (openai.APIError, hu.StreamCut) as exc:
        failure = exc
      attempt += 1
      if status_code == 429 and attempt > MAX_RATE_LIMIT_RETRIES:
        raise failure
      wait = next(waits, None)
      if wait is None:
        raise failure
      left = self.session.time_left()
      if left is not None and left - wait < reserve:
        await self.session.log(
            f"model call failed ({str(failure)[:300]}); no time left to wait {wait}s"
        )
        raise hu.OutOfTime(str(failure)[:300]) from failure
      await self.session.log(
          f"model call failed ({str(failure)[:300]}); again in {wait}s"
      )
      await asyncio.sleep(wait)

  async def stream(
      self,
      tools: list[dict[str, Any]],
      messages: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      head: str | None = None,
  ) -> hu.Reply:
    """Streams a single Chat Completions or Responses API call."""
    left = self.session.time_left()
    self.max_output = self.output_limit()
    reply = hu.Reply()

    async def read() -> None:
      if self.responses:
        await self.respond(tools, reply, messages, tool_choice)
        return
      stream = await self.client.chat.completions.create(
          model=MODEL,
          messages=hu.marked(messages, CACHE_MARK),
          tools=tools,
          tool_choice=tool_choice,
          stream=True,
          stream_options={"include_usage": True},
          **self.effort,
          **{self.token_limit: self.max_output},
      )
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = hu.merged(
            reply.extra, hu.extra_fields(delta, hu.DELTA_FIELDS)
        )
        for part in delta.tool_calls or []:
          reply.add_call(part)

    try:
      timeout = None if left is None else max(1.0, left - reserve)
      await asyncio.wait_for(read(), timeout)
    except (TimeoutError, asyncio.CancelledError) as exc:
      if head is not None:
        self.session.final_message = (
            hu.visible(head + reply.text) or self.session.final_message
        )
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise hu.CutOff() from None
    except openai.APIError as exc:
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          hu.stream_error(said), hu.StreamCut
      ):
        raise
      raise hu.StreamBadRequest(said["message"]) from exc

    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{len(self.messages)}"
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def respond(
      self,
      tools: list[dict[str, Any]],
      reply: hu.Reply,
      messages: list[dict[str, Any]],
      tool_choice: str,
  ) -> None:
    """Streams a single Responses API call into `reply`."""
    effort = self.effort.get("reasoning_effort")
    stream = await self.client.responses.create(
        model=MODEL,
        input=hu.response_input(messages),
        tools=[
            {"type": "function", **t["function"], "strict": False}
            for t in tools
        ],
        tool_choice=tool_choice,
        stream=True,
        store=False,
        include=["reasoning.encrypted_content"],
        max_output_tokens=self.max_output,
        **({"reasoning": {"effort": effort}} if effort else {}),
    )
    async for event in stream:
      kind = getattr(event, "type", "")
      if kind == "response.output_text.delta":
        reply.text += event.delta or ""
      elif kind in ("error", "response.failed"):
        raise hu.stream_error(
            getattr(getattr(event, "response", None), "error", None) or event
        )
      elif kind in ("response.completed", "response.incomplete"):
        done = event.response
        items = [i.model_dump(exclude_none=True) for i in done.output or []]
        reply.extra = {"output_items": items}
        reply.text = "".join(
            part.get("text", "")
            for item in items
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "output_text"
        )
        for item in items:
          if item.get("type") == "function_call":
            reply.calls[len(reply.calls)] = {
                "id": item.get("call_id") or "",
                "name": item.get("name") or "",
                "arguments": item.get("arguments") or "",
                "extra": {},
                "function_extra": {},
            }
        reply.usage = chat_usage(done.usage)
        reason = getattr(done.incomplete_details, "reason", None)
        if kind == "response.completed":
          reply.finish = "tool_calls" if reply.calls else "stop"
        else:
          reply.finish = reason if reason == "content_filter" else "length"

  async def remedy(self, tools: list[dict[str, Any]], error: str) -> bool:
    """Adjusts request parameters or context after a 400 Bad Request."""
    if hu.CONTEXT_FULL.search(error):
      sent, measured = self.max_output, self.learn_context(error)
      if (
          measured
          and self.room() is not None
          and self.room() >= hu.MIN_OUTPUT
          and self.output_limit() < sent
      ):
        return True
      return bool(
          await self.compact(tools, force=True)
          or (not measured and self.output_limit() < sent)
          or self.cut_unread()
      )
    return (
        self.use_responses(error)
        or self.drop_vision(error)
        or self.use_max_tokens(error)
        or self.drop_effort(error)
        or self.shrink_output(error)
    )

  def use_responses(self, error: str) -> bool:
    if self.responses or not hu.RESPONSES_ONLY.search(error):
      return False
    self.responses = True
    return True

  def drop_vision(self, error: str) -> bool:
    if not self.vision_enabled and not hu.VISION_UNSUPPORTED.search(error):
      return False
    if hu.VISION_UNSUPPORTED.search(error) and hu.strip_images(self.messages):
      self.vision_enabled = False
      return True
    return False

  def use_max_tokens(self, error: str) -> bool:
    if (
        self.token_limit != "max_completion_tokens"
        or "max_completion_tokens" not in error
        or not hu.UNSUPPORTED.search(error)
    ):
      return False
    self.token_limit = "max_tokens"
    return True

  def drop_effort(self, error: str) -> bool:
    if not self.effort or not re.search(r"reasoning[._]effort", error):
      return False
    self.effort = {}
    return True

  def shrink_output(self, error: str) -> bool:
    if hu.UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|"
        r"completion) tokens (?:is |of )?(\d+)",
        error,
        re.IGNORECASE,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens",
        error,
        re.IGNORECASE,
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < hu.MIN_OUTPUT:
      return False
    self.output_ceiling = new
    return True

  def learn_context(self, error: str) -> bool:
    window, prompt = hu.WINDOW_RE.search(error), hu.PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  def room(self) -> int | None:
    return (
        self.context_window - self.prompt_tokens - hu.CONTEXT_MARGIN
        if self.context_window
        else None
    )

  def output_limit(self) -> int:
    room = self.room()
    return (
        self.output_ceiling
        if room is None
        else max(hu.MIN_OUTPUT, min(self.output_ceiling, room))
    )

  def compact_at(self) -> int:
    if not self.context_window:
      return COMPACT_AT_TOKENS
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(COMPACT_AT_TOKENS, self.context_window - room - hu.CONTEXT_MARGIN),
    )

  def estimate_prompt_tokens(self) -> int:
    return sum(hu.message_char_estimate(m) for m in self.messages) // 4

  async def record(self, reply: hu.Reply) -> None:
    if reply.usage is None:
      self.prompt_tokens = self.estimate_prompt_tokens()
      return
    self.prompt_tokens = reply.usage.prompt_tokens or 0
    await self.report(reply)

  async def report(self, reply: hu.Reply) -> None:
    usage = reply.usage
    if usage is None:
      return
    cached = (
        getattr(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
        )
        or 0
    )
    await self.session.usage(
        MODEL, usage.prompt_tokens or 0, usage.completion_tokens or 0, cached
    )

  async def run_tool(self, name: str, args: dict[str, Any]) -> str:
    """Dispatches a tool call by `name` inside the task container."""
    await self.session.log(f"{name} {json.dumps(args)[:400]}")
    try:
      if name == "mcp_call":
        name, args = str(args.get("tool", "")), args.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        if name not in self.mcp:
          return f"error: no tool named {name!r}; use mcp_find"
      if name in self.mcp:
        server, t = self.mcp[name]
        return hu.clip(await server.call(t["name"], args))
      if name == "mcp_find":
        return self.find_mcp(str(args.get("query", "")))
      handler = {
          "bash": self.bash,
          "read_file": self.read_file,
          "inspect_image": self.inspect_image,
          "write_file": self.write_file,
          "edit_file": self.edit_file,
      }.get(name)
      return (
          hu.clip(await handler(**args))
          if handler
          else f"error: there is no tool named {name}"
      )
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  def find_mcp(self, query: str) -> str:
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item: tuple[str, tuple[MCPServer, dict[str, Any]]]) -> int:
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return f"no tool matches {query!r}; check the server list in the prompt"
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
        f" {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > hu.TOOL_RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  def path(self, path: str) -> str:
    return posixpath.normpath(
        path if path.startswith("/") else posixpath.join(self.session.workdir, path)
    )

  async def bash(self, command: str, timeout_sec: int = 120) -> str:
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    left = self.session.time_left()
    if left is not None:
      cap = min(cap, max(1, int(left - self.finish_margin)))
    result = await self.session.exec(
        command, taskbridge.positive_int(timeout_sec, 120, cap)
    )
    note = " (timed out)" if result.get("timed_out") else ""
    return (
        f"exit code {result['exit_code']}{note}\n"
        f"{result['output'] or '(no output)'}"
    )

  async def read_file(
      self, path: str, offset: int = 1, limit: int = 2000
  ) -> str:
    resolved = self.path(path)
    data = await self.session.read_file(resolved)
    mime = hu.detect_image_mime(data)
    if mime:
      return (
          f"{resolved} is an image ({mime}, {len(data)} bytes); call"
          " inspect_image to view it visually."
      )
    if b"\0" in data[:8192]:
      return (
          f"{resolved} is a binary file ({len(data)} bytes); inspect it with"
          " bash (python3, unzip -l, pdftotext, ...)"
      )
    lines = data.decode("utf-8", "replace").splitlines()
    if not lines:
      return f"{resolved} is empty"
    start = taskbridge.positive_int(offset, 1)
    if start > len(lines):
      return f"{resolved} has {len(lines)} lines; offset {start} is past EOF"
    count = taskbridge.positive_int(limit, 2000)
    shown = lines[start - 1 : start - 1 + count]
    body = "\n".join(f"{n:6d}\t{line}" for n, line in enumerate(shown, start))
    more = (
        f"\n[lines {start}-{start + len(shown) - 1} of {len(lines)}]"
        if len(shown) < len(lines)
        else ""
    )
    return body + more

  async def inspect_image(self, path: str) -> str:
    if not self.vision_enabled:
      return "error: vision inspection is disabled on this model endpoint"
    resolved = self.path(path)
    data = await self.session.read_file(resolved)
    mime = hu.detect_image_mime(data)
    if not mime:
      return f"error: {resolved} is not a supported PNG/JPEG/GIF/WEBP image"
    if len(data) > MAX_IMAGE_BYTES:
      return (
          f"error: {resolved} is {len(data)} bytes (> 5 MB); resize/crop it in"
          " /tmp with bash before inspecting"
      )
    b64 = base64.b64encode(data).decode()
    if not self._pending_images:
      self._pending_images.append({
          "type": "text",
          "text": "Attached image(s) requested via inspect_image:",
      })
    self._pending_images.append({
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{b64}"},
    })
    return f"queued image {resolved} ({mime}, {len(data)} bytes) for visual inspection"

  async def write_file(
      self, path: str, content: str, append: bool = False
  ) -> str:
    resolved = self.path(path)
    size = await self.session.write_file(resolved, content, append=bool(append))
    return f"{resolved} now holds {size} bytes"

  async def edit_file(
      self, path: str, old_text: str, new_text: str, replace_all: bool = False
  ) -> str:
    resolved = self.path(path)
    text = (await self.session.read_file(resolved)).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {resolved}"
    if count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {resolved}; add context to"
          " make it unique, or set replace_all"
      )
    await self.session.write_file(
        resolved,
        text.replace(old_text, new_text, -1 if replace_all else 1),
    )
    return f"replaced {count if replace_all else 1} occurrence(s) in {resolved}"

  def unread(self) -> list[dict[str, Any]]:
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(
      self, tools: list[dict[str, Any]], force: bool = False
  ) -> bool:
    unread = {id(m) for m in self.unread()}
    results = [
        (n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"
    ]
    cuts: list[int] = []
    size = max(
        self.estimate_prompt_tokens(), self.prompt_tokens if force else 0
    )
    for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
      if force and self.context_window and size <= self.compact_at():
        break
      content = m.get("content")
      if isinstance(content, str) and len(content) > 600 and id(m) not in unread:
        size -= (len(content) - 400) // 4
        m["content"] = (
            content[:400]
            + "\n[... removed to save context; run the tool again if needed ...]"
        )
        cuts.append(n)
    if cuts:
      await self.session.log(f"context: cut {len(cuts)} old tool results")
      self.prompt_tokens = self.estimate_prompt_tokens()
      if (
          not force
          or not self.context_window
          or self.prompt_tokens <= self.compact_at()
      ):
        return True
    cut = len(self.messages) - 6
    while cut > 3 and self.messages[cut]["role"] in ("tool", "user"):
      cut -= 1
    if cut < 10:
      return bool(cuts)
    try:
      notes = await self.stream(
          tools,
          self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
          "none",
          self.finish_margin,
      )
    except (TimeoutError, openai.APIError, hu.StreamCut) as exc:
      await self.session.log(
          f"context: notes failed ({str(exc)[:200] or 'out of time'})"
      )
      return bool(cuts)
    await self.report(notes)
    if notes.finish is None:
      return bool(cuts)
    text = hu.visible(notes.text)
    if not text:
      return bool(cuts)
    if notes.finish == "length":
      text += "\n[the notes were cut off at the output limit]"
    self.messages = (
        self.messages[:2]
        + [{
            "role": "user",
            "content": (
                "Your notes on the work so far (earlier turns were removed to"
                " save context):\n" + text
            ),
        }]
        + self.messages[cut:]
    )
    await self.session.log(f"context: replaced {cut - 2} messages with notes")
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True

  def cut_unread(self) -> bool:
    unread = [
        m
        for m in self.unread()
        if isinstance(m.get("content"), str)
        and len(m["content"]) > 2 * hu.UNREAD_KEEP
    ]
    if not unread:
      return False
    share = None
    if self.context_window:
      rest = (
          self.estimate_prompt_tokens()
          - sum(len(m["content"]) for m in unread) // 4
      )
      share = (self.compact_at() - rest) * 4 // len(unread)
    for m in unread:
      size = len(m["content"])
      keep = size // 2 if share is None or share >= size - 100 else share
      m["content"] = hu.clip(m["content"], max(hu.UNREAD_KEEP, keep))
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True


async def solve(session: taskbridge.Session) -> str:
  """Entry point invoked by `taskbridge.run` for each WebSocket task."""
  print(
      f"task: workdir {session.workdir}, model {MODEL},"
      f" {len(session.mcp_servers)} MCP server(s)",
      file=sys.stderr,
  )
  return await Agent(session).run()


if __name__ == "__main__":
  taskbridge.run(solve)
