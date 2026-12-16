"""Generate Kaggle Writeup figures and cross-model Pareto tables from PLE runs."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import yaml

# Fixed Stage 2 Pareto pricing (USD per 1M tokens, Kaggle discussion/761530).
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float, float]] = {
    "google-cloud/gemini-4-carbon": (4.00, 20.00, 0.20),
    "google-cloud/gemini-4-neon": (3.00, 15.00, 0.15),
    "google-cloud/gemini-4-hydrogen": (1.50, 7.50, 0.075),
    "google-cloud/gemini-4-argon": (4.00, 20.00, 0.20),
    "google-cloud/gemini-3.8-flash": (1.50, 7.50, 0.15),
    "google-cloud/gemini-3.1-pro-preview": (2.00, 12.00, 0.20),
    "google-cloud/gemma-4-26b": (0.15, 0.60, 0.015),
    "google-cloud/claude-opus-5-5": (4.00, 20.00, 0.20),
    "google-cloud/gpt-oss-120b": (0.09, 0.36, 0.09),
    "google-cloud/glm-5.2": (1.40, 4.40, 0.14),
    "google-cloud/llama-4-maverick": (0.35, 1.15, 0.35),
}


def compute_cost_usd(
    model_api: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
) -> float:
  """Computes fixed competition cost in USD for a model usage record."""
  in_rate, out_rate, cache_rate = MODEL_PRICING_USD_PER_1M.get(
      model_api, (0.0, 0.0, 0.0)
  )
  uncached_in = max(0, input_tokens - cache_read_tokens)
  return (
      uncached_in * in_rate
      + cache_read_tokens * cache_rate
      + output_tokens * out_rate
  ) / 1_000_000.0


def render_architecture_diagram(out_path: pathlib.Path) -> None:
  """Draws Figure 1: the ple-forge multi-stage harness architecture."""
  fig, ax = plt.subplots(figsize=(11, 5.5), dpi=200)
  ax.set_xlim(0, 11)
  ax.set_ylim(0, 5.5)
  ax.axis("off")

  def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str) -> None:
    rect = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.1,rounding_size=0.12",
        facecolor=fc,
        edgecolor="#2b3a4a",
        linewidth=1.3,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2,
        y + h - 0.32,
        title,
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#111827",
    )
    ax.text(
        x + w / 2,
        y + h / 2 - 0.14,
        body,
        ha="center",
        va="center",
        fontsize=8,
        color="#374151",
    )

  def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#374151"},
    )
    if label:
      ax.text(
          (x1 + x2) / 2,
          (y1 + y2) / 2 + 0.14,
          label,
          ha="center",
          va="bottom",
          fontsize=7.5,
          color="#1f2937",
      )

  box(
      0.3,
      3.1,
      2.1,
      1.6,
      "1. Reconnaissance\n& Planner",
      "Read-only tools + MCP\nExtract paths, codes,\nunits & constraints\n(8% time cap)",
      "#e8f1fa",
  )
  box(
      3.0,
      3.1,
      2.4,
      1.6,
      "2. Execution Worker",
      "bash, paged read_file,\ninspect_image (vision),\nwrite/edit_file, MCP\nPrefix cache + compact",
      "#e7f6ec",
  )
  box(
      6.0,
      3.1,
      2.1,
      1.6,
      "3. Deterministic\nFile Audit",
      "Verify target paths,\nZIP/XLSX/DOCX CRC,\nIFC header, Python AST,\nnon-empty outputs",
      "#fef3c7",
  )
  box(
      8.6,
      3.1,
      2.1,
      1.6,
      "4. Independent\nVerifier",
      "Fresh context, read-only\nRecompute numbers,\ncheck constraints\nPASS or numbered gaps",
      "#fce7f3",
  )
  box(
      1.3,
      0.45,
      8.4,
      1.55,
      "Task Container Bridge (WebSocket Protocol v1 + Adaptive Model Transport)",
      "taskbridge.Session: exec (600s), read_file, write_file (10 MB chunking), Streamable HTTP MCP\n"
      "Model transport: Streaming Chat/Responses, 400 recovery (drop_vision, effort, max_tokens, compact), wrap-up reserve",
      "#f3f4f6",
  )

  arrow(2.45, 3.9, 2.95, 3.9, "Plan")
  arrow(5.45, 3.9, 5.95, 3.9, "Draft")
  arrow(8.15, 3.9, 8.55, 3.9, "Audit")
  ax.annotate(
      "",
      xy=(4.2, 4.78),
      xytext=(9.65, 4.78),
      arrowprops={
          "arrowstyle": "->",
          "lw": 1.3,
          "color": "#b91c1c",
          "connectionstyle": "arc3,rad=0.16",
      },
  )
  ax.text(
      6.9,
      5.24,
      "Gaps found (up to 2 fix rounds while budget > 90s)",
      ha="center",
      va="bottom",
      fontsize=8.5,
      color="#b91c1c",
  )
  arrow(4.2, 3.05, 4.2, 2.05)
  arrow(7.05, 3.05, 7.05, 2.05)

  fig.tight_layout()
  out_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_path, dpi=200)
  plt.close(fig)


def summarize_results(
    dev_set_path: pathlib.Path, results_paths: list[pathlib.Path], out_dir: pathlib.Path
) -> None:
  """Generates Figure 2 (score vs cost), Figure 3 (dev failure breakdown), and summary JSON."""
  dev_data = yaml.safe_load(dev_set_path.read_text(encoding="utf-8"))
  domain_by_id = {t["id"]: t["domain"] for t in dev_data["tasks"]}

  runs_summary: list[dict[str, Any]] = []
  latest_tasks: dict[str, dict[str, Any]] = {}

  for rpath in results_paths:
    raw = json.loads(rpath.read_text(encoding="utf-8"))
    label = raw.get("label") or rpath.parent.name
    model_api = raw.get("model_api", "")
    tasks = raw.get("tasks", {})
    scores: list[float] = []
    total_cost = 0.0
    for tid, tinfo in tasks.items():
      score = float(tinfo.get("reward", 0.0) or 0.0)
      scores.append(score)
      usage = tinfo.get("usage") or {}
      total_cost += compute_cost_usd(
          model_api,
          int(usage.get("input_tokens", 0)),
          int(usage.get("output_tokens", 0)),
          int(usage.get("cache_read_tokens", 0)),
      )
      latest_tasks[tid] = {
          "score": score,
          "status": tinfo.get("ended", "unknown"),
          "domain": domain_by_id.get(tid, "Unknown"),
      }
    mean_score = sum(scores) / max(1, len(dev_data["tasks"]))
    runs_summary.append({
        "label": label,
        "model_api": model_api,
        "mean_score": round(mean_score, 4),
        "total_cost_usd": round(total_cost, 3),
        "n_tasks": len(scores),
    })

  if runs_summary:
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
    xs = [r["total_cost_usd"] for r in runs_summary]
    ys = [r["mean_score"] for r in runs_summary]
    ax.scatter(xs, ys, s=70, color="#1d4ed8")
    for r in runs_summary:
      ax.annotate(
          r["label"],
          (r["total_cost_usd"], r["mean_score"]),
          textcoords="offset points",
          xytext=(6, 5),
          fontsize=8,
      )
    ax.set_xlabel("Total Dev-Set Cost (USD, fixed Model Garden rates)")
    ax.set_ylabel("Mean Dev Score (29 tasks)")
    ax.set_title("Score vs. Cost Across Models & Ablations")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_score_vs_cost.png", dpi=200)
    plt.close(fig)

  if latest_tasks:
    domains = sorted({v["domain"] for v in latest_tasks.values()})
    pass_counts = []
    partial_counts = []
    zero_counts = []
    for dom in domains:
      items = [v for v in latest_tasks.values() if v["domain"] == dom]
      pass_counts.append(sum(1 for i in items if i["score"] >= 0.7))
      partial_counts.append(sum(1 for i in items if 0.0 < i["score"] < 0.7))
      zero_counts.append(sum(1 for i in items if i["score"] <= 0.0))

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
    x = range(len(domains))
    ax.bar(x, pass_counts, label="Strong (>=0.7)", color="#16a34a")
    ax.bar(
        x,
        partial_counts,
        bottom=pass_counts,
        label="Partial (0.01-0.69)",
        color="#f59e0b",
    )
    bottoms = [p + q for p, q in zip(pass_counts, partial_counts)]
    ax.bar(x, zero_counts, bottom=bottoms, label="Zero / Failed", color="#dc2626")
    ax.set_xticks(list(x))
    ax.set_xticklabels(domains, rotation=15, ha="right")
    ax.set_ylabel("Dev Tasks (count)")
    ax.set_title("29-Task Dev-Set Outcome Breakdown by Domain")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_dev_failures.png", dpi=200)
    plt.close(fig)

  summary_path = out_dir / "summary.json"
  summary_path.write_text(json.dumps(runs_summary, indent=2), encoding="utf-8")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--dev-set",
      type=pathlib.Path,
      default=pathlib.Path("../ple/eval/dev_set.yaml"),
  )
  parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("figures"))
  parser.add_argument("results", nargs="*", type=pathlib.Path)
  args = parser.parse_args()

  args.out.mkdir(parents=True, exist_ok=True)
  render_architecture_diagram(args.out / "fig1_architecture.png")
  if args.results:
    summarize_results(args.dev_set, args.results, args.out)


if __name__ == "__main__":
  main()
