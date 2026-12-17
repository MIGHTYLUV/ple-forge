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

"""Pure utilities, streaming accumulation, and audit helpers for ple-forge."""

from __future__ import annotations

import asyncio
import json
import re
import shlex
from typing import Any

import openai

TOOL_RESULT_CHARS = 30_000
MIN_OUTPUT = 1024
UNREAD_KEEP = 600
CONTEXT_MARGIN = 1024

IMAGE_MAGIC = {
    b"\x89PNG": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"GIF8": "image/gif",
    b"RIFF": "image/webp",
}

CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.IGNORECASE,
)
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.IGNORECASE,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.IGNORECASE,
)
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support"
    r"|not (allowed|permitted)|extra (inputs|fields)|unexpected",
    re.IGNORECASE,
)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
VISION_UNSUPPORTED = re.compile(
    r"image_url|vision|multimodal|does not support images|cannot process images"
    r"|image input",
    re.IGNORECASE,
)

CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})

PATH_RE = re.compile(
    r"(?:/(?:filesystem|app)/(?:files|output|tools/\.apps_data)?[^\s`\"'<>(),;]+)"
)


class OutOfTime(Exception):
  """Raised when retrying a failed model call would exceed the time budget."""


class CutOff(asyncio.TimeoutError):
  """Raised when a streamed reply is cut off by its per-call deadline."""


class StreamBadRequest(openai.OpenAIError):
  """Raised when an SSE stream reports a non-retryable bad request error."""


class StreamCut(openai.OpenAIError):
  """Raised when an SSE stream ends before reporting a finish reason."""


def tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  """Builds an OpenAI function-tool definition dictionary."""
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
  """Truncates `text` in the middle if it exceeds `limit` characters."""
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-(limit - head):]}"
  )


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  """Parses a tool call's arguments into a dict or returns an error string."""

  def reject(constant: str) -> None:
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise TypeError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except (TypeError, ValueError) as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def unique_name(name: str, taken: Any) -> str:
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`."""
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def visible(text: str) -> str:
  """Strips `<think>...</think>` and `<thought>...</thought>` blocks from `text`."""
  cleaned = re.sub(
      r"<(think|thought)>.*?(</\1>|$)", "", text or "", flags=re.DOTALL
  )
  return cleaned.strip()


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  """Extracts non-null extra fields from a streamed SDK object `part`."""
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  """Accumulates streamed Claude `thinking_blocks` deltas."""
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def merged(old: Any, new: Any, key: str = "") -> Any:
  """Merges a single delta's extra field value `new` into `old`."""
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def signed(block: Any) -> bool:
  """Returns whether `block` has a `signature` or redacted `data` field."""
  return isinstance(block, dict) and bool(
      block.get("signature") or block.get("data")
  )


def drop_thinking(
    message: dict[str, Any], unless: Any = lambda block: False
) -> dict[str, Any]:
  """Filters `thinking_blocks` in `message`, keeping blocks matching `unless`."""
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if unless(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(
      fields.get("thinking_blocks"), list
  ):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
    }
  return message


def marked(
    messages: list[dict[str, Any]], cache_mark: bool
) -> list[dict[str, Any]]:
  """Marks system and newest message with ephemeral cache control for Claude."""
  if not cache_mark or not messages:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    elif isinstance(content, list) and content:
      parts = list(content)
      parts[-1] = {**parts[-1], "cache_control": {"type": "ephemeral"}}
      out[i] = {**m, "content": parts}
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def strip_images(messages: list[dict[str, Any]]) -> bool:
  """Replaces `image_url` parts in user messages with a text fallback notice."""
  changed = False
  for m in messages:
    content = m.get("content")
    if not isinstance(content, list):
      continue
    new_parts = []
    for part in content:
      if isinstance(part, dict) and part.get("type") == "image_url":
        changed = True
        new_parts.append({
            "type": "text",
            "text": "[image omitted: model endpoint does not support image_url]",
        })
      else:
        new_parts.append(part)
    m["content"] = new_parts
  return changed


def message_char_estimate(message: dict[str, Any]) -> int:
  """Estimates character weight of a message without inflating on image data URIs."""
  content = message.get("content")
  if isinstance(content, list):
    total = 0
    for part in content:
      if isinstance(part, dict) and part.get("type") == "image_url":
        total += 4096
      else:
        total += len(json.dumps(part))
    rest = {k: v for k, v in message.items() if k not in ("output_items", "content")}
    return total + len(json.dumps(rest))
  return len(
      json.dumps({k: v for k, v in message.items() if k != "output_items"})
  )


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Converts Chat Completions messages into Responses API input items."""
  items: list[dict[str, Any]] = []
  for m in messages:
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      content = m["content"]
      if isinstance(content, list):
        converted = []
        for part in content:
          if isinstance(part, dict) and part.get("type") == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            converted.append({"type": "input_image", "image_url": url})
          elif isinstance(part, dict) and part.get("type") == "text":
            converted.append(
                {"type": "input_text", "text": part.get("text", "")}
            )
          else:
            converted.append(part)
        items.append({"role": m["role"], "content": converted})
      else:
        items.append({"role": m["role"], "content": content})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = next(calls, None) if item.get("type") == "function_call" else None
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      items += [
          {
              "type": "function_call",
              "call_id": c["id"],
              "name": c["function"]["name"],
              "arguments": c["function"]["arguments"],
          }
          for c in m.get("tool_calls") or []
      ]
  return items


def stream_error(error: Any) -> openai.OpenAIError:
  """Classifies an in-stream error object as a bad request or a truncated stream."""

  def field(name: str) -> Any:
    return error.get(name) if isinstance(error, dict) else getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"the stream reported an error: {message}")


def detect_image_mime(data: bytes) -> str | None:
  """Detects supported raster image MIME types from magic bytes."""
  mime = next(
      (m for magic, m in IMAGE_MAGIC.items() if data.startswith(magic)), None
  )
  if mime == "image/webp" and data[8:12] != b"WEBP":
    return None
  return mime


def extract_candidate_paths(*texts: str) -> list[str]:
  """Extracts unique candidate deliverable paths from instruction/plan text."""
  seen: set[str] = set()
  ordered: list[str] = []
  for text in texts:
    for match in PATH_RE.findall(text or ""):
      cleaned = match.rstrip(".,;:)]}'\"")
      if cleaned and cleaned not in seen:
        seen.add(cleaned)
        ordered.append(cleaned)
  return ordered[:40]


def build_audit_command(paths: list[str]) -> str:
  """Builds a read-only shell command verifying deliverable paths and integrity."""
  payload = json.dumps(paths)
  script = (
      "import ast, io, json, math, os, re, zipfile\n"
      f"targets = json.loads({payload!r})\n"
      "roots = ['/app/files', '/app/output', '/filesystem']\n"
      "try:\n"
      "    import openpyxl\n"
      "except ImportError:\n"
      "    openpyxl = None\n"
      "templates = {}\n"
      "for tr in ('templates', './templates', '00_admin'):\n"
      "    if os.path.isdir(tr):\n"
      "        for fn in sorted(os.listdir(tr)):\n"
      "            if fn.lower().endswith('.xlsx') and openpyxl:\n"
      "                try:\n"
      "                    twb = openpyxl.load_workbook(os.path.join(tr, fn), read_only=True, data_only=True)\n"
      "                    ts = {}\n"
      "                    for sn in twb.sheetnames:\n"
      "                        row1 = next(twb[sn].iter_rows(min_row=1, max_row=1, values_only=True), ())\n"
      "                        ts[sn] = [str(v).strip() for v in row1 if v is not None and str(v).strip()]\n"
      "                    templates[fn.lower()] = ts\n"
      "                except Exception: pass\n"
      "def inspect_xlsx(raw, name=''):\n"
      "    if not openpyxl: return {}\n"
      "    wb = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)\n"
      "    out, bad_cells = {}, 0\n"
      "    for sn in wb.sheetnames:\n"
      "        ws = wb[sn]\n"
      "        rows_iter = ws.iter_rows(values_only=True)\n"
      "        first = next(rows_iter, ())\n"
      "        hdr = [str(v).strip() for v in first if v is not None and str(v).strip()]\n"
      "        rc = 1 if any(v is not None for v in first) else 0\n"
      "        for row in rows_iter:\n"
      "            rc += 1\n"
      "            for v in row:\n"
      "                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)): bad_cells += 1\n"
      "                elif isinstance(v, str) and v in ('#REF!', '#DIV/0!', '#VALUE!', '#NAME?', '#N/A', 'NaN', 'Infinity'): bad_cells += 1\n"
      "        out[sn] = {'rows': rc, 'headers': hdr[:25]}\n"
      "    issues = []\n"
      "    if bad_cells: issues.append(f'{bad_cells} NaN/Inf/Excel error cell(s)')\n"
      "    base = os.path.basename(name).lower()\n"
      "    tmpl = next((ts for tn, ts in templates.items() if base.replace('.xlsx','') in tn), None)\n"
      "    if tmpl is None and len(templates) == 1: tmpl = next(iter(templates.values()))\n"
      "    if tmpl:\n"
      "        for sn, thdr in tmpl.items():\n"
      "            if sn not in out: issues.append(f'missing sheet {sn}')\n"
      "            else:\n"
      "                miss = [c for c in thdr if c not in out[sn]['headers']]\n"
      "                if miss: issues.append(f'{sn}: missing cols {miss[:8]}')\n"
      "    return {'sheets': out, 'issues': issues}\n"
      "def check_file(p):\n"
      "    st = os.stat(p)\n"
      "    info = {'path': p, 'size': st.st_size, 'ok': st.st_size > 0}\n"
      "    ext = os.path.splitext(p)[1].lower()\n"
      "    try:\n"
      "        if ext == '.zip':\n"
      "            with zipfile.ZipFile(p) as z:\n"
      "                bad = z.testzip()\n"
      "                names = z.namelist()\n"
      "                info['entries'] = len(names)\n"
      "                info['zip_files'] = {n: z.getinfo(n).file_size for n in names[:30]}\n"
      "                if bad is not None: info['ok'] = False; info['error'] = f'bad zip entry {bad}'\n"
      "                for n in names:\n"
      "                    if n.lower().endswith('.xlsx'):\n"
      "                        xr = inspect_xlsx(z.read(n), n)\n"
      "                        info.setdefault('xlsx', {})[n] = xr\n"
      "                        if xr.get('issues'): info['ok'] = False; info['error'] = '; '.join(xr['issues'])\n"
      "                    elif n.lower().endswith(('.md', '.txt')) and z.getinfo(n).file_size < 120:\n"
      "                        info.setdefault('warnings', []).append(f'{n} is very small ({z.getinfo(n).file_size} bytes)')\n"
      "        elif ext == '.xlsx':\n"
      "            with open(p, 'rb') as f: xr = inspect_xlsx(f.read(), p)\n"
      "            info['xlsx'] = xr\n"
      "            if xr.get('issues'): info['ok'] = False; info['error'] = '; '.join(xr['issues'])\n"
      "        elif ext == '.docx':\n"
      "            with zipfile.ZipFile(p) as z:\n"
      "                bad = z.testzip(); info['entries'] = len(z.namelist())\n"
      "                if bad is not None: info['ok'] = False; info['error'] = f'bad zip entry {bad}'\n"
      "        elif ext == '.py':\n"
      "            with open(p, 'r', encoding='utf-8') as f: ast.parse(f.read(), filename=p)\n"
      "        elif ext == '.json':\n"
      "            with open(p, 'r', encoding='utf-8') as f: json.load(f)\n"
      "        elif ext == '.ifc':\n"
      "            with open(p, 'r', encoding='utf-8', errors='replace') as f:\n"
      "                content = f.read()\n"
      "            if 'ISO-10303-21' not in content[:512]:\n"
      "                info['ok'] = False; info['error'] = 'missing ISO-10303-21 header'\n"
      "            elif re.search(r\"IfcShapeRepresentation\\([^;]*,\\(\\d+\\)\\)\", content, re.I):\n"
      "                info['ok'] = False; info['error'] = 'invalid STEP entity ref without # in IfcShapeRepresentation'\n"
      "            else:\n"
      "                if 'DATA;' in content:\n"
      "                    data_part = content.split('DATA;', 1)[1]\n"
      "                    defined = set(re.findall(r'(?m)^\\s*#(\\d+)\\s*=', data_part))\n"
      "                    used = set(re.findall(r'#(\\d+)', re.sub(r\"'[^']*'\", '', data_part)))\n"
      "                    missing_refs = sorted(used - defined, key=int)\n"
      "                    info['ifc_buildings'] = len(re.findall(r'=\\s*IFCBUILDING\\s*\\(', content, re.I))\n"
      "                    info['ifc_storeys'] = len(re.findall(r'=\\s*IFCBUILDINGSTOREY\\s*\\(', content, re.I))\n"
      "                    if missing_refs:\n"
      "                        info['ok'] = False; info['error'] = f'undefined STEP refs #{missing_refs[:5]}'\n"
      "                try:\n"
      "                    import ifcopenshell, ifcopenshell.geom\n"
      "                    m = ifcopenshell.open(p)\n"
      "                    info['ifc_entities'] = len(list(m))\n"
      "                    info['ifc_buildings'] = len(m.by_type('IfcBuilding'))\n"
      "                    info['ifc_storeys'] = len(m.by_type('IfcBuildingStorey'))\n"
      "                    settings = ifcopenshell.geom.settings()\n"
      "                    geom_errs = []\n"
      "                    for b in m.by_type('IfcBuilding'):\n"
      "                        if getattr(b, 'Representation', None) is not None:\n"
      "                            try: ifcopenshell.geom.create_shape(settings, b)\n"
      "                            except Exception as ge: geom_errs.append(f'{getattr(b, \"Name\", \"?\")}: {ge}')\n"
      "                    if geom_errs:\n"
      "                        info['ok'] = False; info['error'] = f'tessellation failed: {geom_errs[:3]}'\n"
      "                except ImportError:\n"
      "                    pass\n"
      "    except Exception as exc:\n"
      "        info['ok'] = False; info['error'] = f'{type(exc).__name__}: {exc}'\n"
      "    return info\n"
      "report = {'targets': [], 'recent_outputs': [], 'workspace_checkers': []}\n"
      "for fn in sorted(os.listdir('.')):\n"
      "    if fn.endswith('.py') and any(k in fn.lower() for k in ('oracle', 'check', 'validat', 'verify')):\n"
      "        with open(fn, 'r', encoding='utf-8', errors='replace') as cf:\n"
      "            head = ''.join(cf.readlines()[:15])\n"
      "        report['workspace_checkers'].append({'script': fn, 'head': head})\n"
      "for t in targets:\n"
      "    if not os.path.exists(t):\n"
      "        report['targets'].append({'path': t, 'exists': False})\n"
      "    elif os.path.isdir(t):\n"
      "        files = [os.path.join(r, fn) for r, _, fns in os.walk(t) for fn in fns]\n"
      "        report['targets'].append({'path': t, 'exists': True, 'dir': True, 'file_count': len(files)})\n"
      "    else:\n"
      "        entry = check_file(t); entry['exists'] = True; report['targets'].append(entry)\n"
      "for root in roots:\n"
      "    if not os.path.isdir(root): continue\n"
      "    for r, dirs, fns in os.walk(root):\n"
      "        dirs[:] = [d for d in dirs if not d.startswith('.') or d == '.apps_data']\n"
      "        for fn in fns:\n"
      "            p = os.path.join(r, fn)\n"
      "            if '/output/' in p or '/submission/' in p or root == '/app/output':\n"
      "                report['recent_outputs'].append(check_file(p))\n"
      "        if len(report['recent_outputs']) >= 30: break\n"
      "print(json.dumps(report, indent=2))\n"
  )
  return f"python3 -c {shlex.quote(script)}"


class Reply:
  """Accumulates a streamed chat-completion response and its tool calls."""

  def __init__(self) -> None:
    self.text = ""
    self.reasoning = ""
    self.calls: dict[int, dict[str, Any]] = {}
    self.usage: Any = None
    self.finish: str | None = None
    self.extra: dict[str, Any] = {}
    self._by_index: dict[int, int] = {}
    self._by_id: dict[str, int] = {}
    self._last: int | None = None

  def add_call(self, part: Any) -> None:
    """Adds one streamed tool-call delta to the accumulated calls."""
    index = getattr(part, "index", None)
    call_id = getattr(part, "id", None) or ""
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if (
        key is not None
        and call_id
        and self.calls[key]["id"] not in ("", call_id)
    ):
      key = None
    if (
        key is not None
        and not call_id
        and name
        and self._another_call(self.calls[key], name)
    ):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call: dict[str, Any], name: str) -> bool:
    """Checks whether a nameless-ID delta for `name` starts a new tool call."""
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    """Builds the assistant message dict for the conversation history."""
    message: dict[str, Any] = {
        **self.extra,
        "role": "assistant",
        "content": self.text or None,
    }
    if self.calls:
      message["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      message["reasoning_content"] = self.reasoning
    return drop_thinking(message, unless=signed)
