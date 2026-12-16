"""Audit and humanize Markdown writeup prose using jkleeedo/Humanizer-2B."""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

RUNTIME_DIR = (
    pathlib.Path(__file__).resolve().parents[2]
    / "tools"
    / "humanizer"
    / "runtime"
)
sys.path.insert(0, str(RUNTIME_DIR))

import guard
import score


def split_blocks(text: str) -> list[str]:
  """Splits Markdown text into blocks separated by blank lines."""
  return text.split("\n\n")


def is_prose_block(block: str) -> bool:
  """Returns whether a Markdown block is prose safe to evaluate/rewrite."""
  s = block.strip()
  if not s or s.startswith(("#", "|", "```", "---", "*(Insert", "**Repository")):
    return False
  return "[PENDING" not in s


def audit_markdown(text: str, lang: str = "en") -> tuple[int, list[dict]]:
  """Audits every prose block using Humanizer-2B's score.py and guard.py."""
  words = len(re.findall(r"\S+", text))
  findings: list[dict] = []
  for idx, block in enumerate(split_blocks(text), 1):
    if not is_prose_block(block):
      continue
    s = block.strip()
    t = score.tells(s, lang)
    findings.append({
        "block": idx,
        "cost": round(t.cost(), 2),
        "voiced": score.voiced(s, lang),
        "needs_rewrite": guard.needs_rewrite(s, lang),
        "tells": repr(t),
        "preview": s[:80],
    })
  return words, findings


def humanize_markdown(
    text: str, base_url: str, model: str, lang: str = "en"
) -> tuple[str, list[str]]:
  """Runs Humanizer-2B guard.humanize over prose blocks needing rewrites."""
  out_blocks: list[str] = []
  actions: list[str] = []
  for idx, block in enumerate(split_blocks(text), 1):
    if not is_prose_block(block):
      out_blocks.append(block)
      continue
    rewritten, status = guard.humanize(
        block.strip(), lang, base=base_url, model=model
    )
    actions.append(f"block {idx}: {status}")
    out_blocks.append(rewritten)
  return "\n\n".join(out_blocks), actions


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "path",
      type=pathlib.Path,
      default=pathlib.Path("WRITEUP_DRAFT.md"),
      nargs="?",
  )
  parser.add_argument("--lang", default="en")
  parser.add_argument("--rewrite", action="store_true")
  parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
  parser.add_argument("--model", default="humanizer")
  parser.add_argument("--in-place", action="store_true")
  args = parser.parse_args()

  raw = args.path.read_text(encoding="utf-8")
  words, findings = audit_markdown(raw, args.lang)
  flagged = [f for f in findings if f["needs_rewrite"] or f["cost"] > 0]
  print(f"File: {args.path} | Words: {words}/2000 | Prose blocks: {len(findings)} | Flagged: {len(flagged)}")
  for item in findings:
    print(
        f"  block {item['block']}: cost={item['cost']:.2f} "
        f"voiced={item['voiced']} rewrite={item['needs_rewrite']} | {item['preview']!r}"
    )

  if args.rewrite:
    updated, actions = humanize_markdown(
        raw, base_url=args.base_url, model=args.model, lang=args.lang
    )
    print("Rewrite actions:", ", ".join(actions) or "none")
    if args.in_place:
      args.path.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
  main()
