"""Generate Kaggle Writeup figures and cross-model Pareto tables from PLE runs."""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import yaml

# Fixed Stage 2 Pareto pricing (USD per 1M tokens, Kaggle discussion/761530):
# (input_usd, output_usd, cache_read_usd).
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

# Local provider model IDs that map directly to a Stage 2 model tier.
LOCAL_STAGE2_ALIASES: dict[str, str] = {
    "gemma-4-26b-a4b-it": "google-cloud/gemma-4-26b",
    "gemini/gemma-4-26b-a4b-it": "google-cloud/gemma-4-26b",
    "gemini/gemini-4-hydrogen": "google-cloud/gemini-4-hydrogen",
    "gemini/gemini-4-neon": "google-cloud/gemini-4-neon",
    "gemini/gemini-4-carbon": "google-cloud/gemini-4-carbon",
    "gemini/gemini-4-argon": "google-cloud/gemini-4-argon",
    "gemini/gemini-3.8-flash": "google-cloud/gemini-3.8-flash",
    "gemini/gemini-3.1-pro-preview": "google-cloud/gemini-3.1-pro-preview",
    "anthropic/claude-opus-5-5": "google-cloud/claude-opus-5-5",
}

# Explicit Stage 2 proxy tiers for local dev models not in the 11-model list.
LOCAL_PROXY_TIERS: dict[str, str] = {
    "gemini/gemini-3.1-flash-lite": "google-cloud/gemma-4-26b",
    "gemini/gemini-3.5-flash-lite": "google-cloud/gemma-4-26b",
}


@dataclasses.dataclass(frozen=True)
class PricingInfo:
  """Resolved USD/1M pricing and provenance for a model identifier."""

  rates: tuple[float, float, float]
  pricing_ref: str
  pricing_source: str
  is_proxy: bool


def resolve_model_pricing(model_api: str) -> PricingInfo:
  """Maps Stage 2 and local dev model identifiers to pricing and provenance."""
  norm = model_api.strip()
  if norm in MODEL_PRICING_USD_PER_1M:
    return PricingInfo(
        rates=MODEL_PRICING_USD_PER_1M[norm],
        pricing_ref=norm,
        pricing_source="stage2_exact",
        is_proxy=False,
    )

  if norm in LOCAL_STAGE2_ALIASES:
    ref = LOCAL_STAGE2_ALIASES[norm]
    return PricingInfo(
        rates=MODEL_PRICING_USD_PER_1M[ref],
        pricing_ref=ref,
        pricing_source="stage2_mapped",
        is_proxy=False,
    )

  # Strip local provider prefix (e.g. gemini/, openai-compatible/, anthropic/).
  stripped = norm
  for prefix in ("gemini/", "anthropic/", "openai/", "openai-compatible/"):
    if stripped.startswith(prefix):
      stripped = stripped[len(prefix) :]
      break
  tail = stripped.rsplit("/", 1)[-1]

  for candidate in (f"google-cloud/{stripped}", f"google-cloud/{tail}"):
    if candidate in MODEL_PRICING_USD_PER_1M:
      return PricingInfo(
          rates=MODEL_PRICING_USD_PER_1M[candidate],
          pricing_ref=candidate,
          pricing_source="stage2_mapped",
          is_proxy=False,
      )
  if tail in LOCAL_STAGE2_ALIASES:
    ref = LOCAL_STAGE2_ALIASES[tail]
    return PricingInfo(
        rates=MODEL_PRICING_USD_PER_1M[ref],
        pricing_ref=ref,
        pricing_source="stage2_mapped",
        is_proxy=False,
    )

  if norm in LOCAL_PROXY_TIERS:
    ref = LOCAL_PROXY_TIERS[norm]
    return PricingInfo(
        rates=MODEL_PRICING_USD_PER_1M[ref],
        pricing_ref=ref,
        pricing_source=f"proxy:{ref}",
        is_proxy=True,
    )

  lowered = norm.lower()
  if "flash-lite" in lowered:
    ref = "google-cloud/gemma-4-26b"
    return PricingInfo(
        rates=MODEL_PRICING_USD_PER_1M[ref],
        pricing_ref=ref,
        pricing_source=f"proxy:{ref}",
        is_proxy=True,
    )
  if lowered.startswith("gemini/") and "flash" in lowered:
    ref = "google-cloud/gemini-3.8-flash"
    return PricingInfo(
        rates=MODEL_PRICING_USD_PER_1M[ref],
        pricing_ref=ref,
        pricing_source=f"proxy:{ref}",
        is_proxy=True,
    )
  if "deepseek" in lowered:
    ref = (
        "google-cloud/gpt-oss-120b"
        if ("free" in lowered or "flash" in lowered)
        else "google-cloud/glm-5.2"
    )
    return PricingInfo(
        rates=MODEL_PRICING_USD_PER_1M[ref],
        pricing_ref=ref,
        pricing_source=f"proxy:{ref}",
        is_proxy=True,
    )
  if lowered.startswith("openai-compatible/"):
    ref = "google-cloud/llama-4-maverick"
    return PricingInfo(
        rates=MODEL_PRICING_USD_PER_1M[ref],
        pricing_ref=ref,
        pricing_source=f"proxy:{ref}",
        is_proxy=True,
    )

  return PricingInfo(
      rates=(0.0, 0.0, 0.0),
      pricing_ref="unpriced",
      pricing_source="unpriced",
      is_proxy=True,
  )


def compute_cost_usd(
    model_api: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
) -> float:
  """Computes competition (or mapped proxy) cost in USD for a token record."""
  in_rate, out_rate, cache_rate = resolve_model_pricing(model_api).rates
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
      "Verify target paths,\nZIP/XLSX schema & NaN,\nIFC STEP/geom, AST,\nworkspace checkers",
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


def collect_results_paths(inputs: list[pathlib.Path]) -> list[pathlib.Path]:
  """Expands files or run directories into a sorted list of results.json paths."""
  found: list[pathlib.Path] = []
  seen: set[pathlib.Path] = set()
  for path in inputs:
    if path.is_dir():
      direct = path / "results.json"
      candidates = [direct] if direct.is_file() else sorted(path.glob("*/results.json"))
    else:
      candidates = [path] if path.is_file() else []
    for cand in candidates:
      resolved = cand.resolve()
      if resolved not in seen:
        seen.add(resolved)
        found.append(cand)
  return found


def iter_run_tasks(raw: dict[str, Any]) -> list[dict[str, Any]]:
  """Normalizes eval/run.py list-style and legacy dict-style task entries."""
  tasks_field = raw.get("tasks")
  items: list[tuple[str, dict[str, Any]]] = []
  if isinstance(tasks_field, list):
    for row in tasks_field:
      if isinstance(row, dict) and row.get("id"):
        items.append((str(row["id"]), row))
  elif isinstance(tasks_field, dict):
    for tid, row in tasks_field.items():
      if isinstance(row, dict):
        items.append((str(tid), row))

  normalized: list[dict[str, Any]] = []
  for tid, row in items:
    raw_score = row.get("score")
    if raw_score is None:
      raw_score = row.get("reward")
    score = float(raw_score or 0.0)
    kind = str(row.get("kind") or "")
    status = str(row.get("status") or "unknown")
    if "measured" in row:
      measured = bool(row["measured"])
    else:
      measured = kind not in ("not run", "not started")
    tokens = row.get("tokens") or row.get("usage") or {}
    if not isinstance(tokens, dict):
      tokens = {}
    in_tok = int(tokens.get("input", tokens.get("input_tokens", 0)) or 0)
    out_tok = int(tokens.get("output", tokens.get("output_tokens", 0)) or 0)
    cache_tok = int(tokens.get("cache", tokens.get("cache_read_tokens", 0)) or 0)
    normalized.append({
        "id": tid,
        "score": score,
        "measured": measured,
        "status": status,
        "kind": kind,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cache_read_tokens": cache_tok,
        "seconds": row.get("seconds"),
    })
  return normalized


def _short_model_label(model_api: str) -> str:
  """Shortens provider prefixes for clean plot annotations."""
  for prefix in ("google-cloud/", "openai-compatible/", "gemini/", "anthropic/", "openai/"):
    if model_api.startswith(prefix):
      return model_api[len(prefix) :]
  return model_api


def _should_replace_task(existing: dict[str, Any] | None, candidate: dict[str, Any]) -> bool:
  """Returns True when candidate should overwrite existing for (model, task_id)."""
  if existing is None:
    return True
  # Keep a completed measurement when a later partial batch marks it unmeasured.
  return not (existing["measured"] and not candidate["measured"])


def _build_entry_summary(
    label: str,
    model_api: str,
    tasks_by_id: dict[str, dict[str, Any]],
    dev_tasks: list[dict[str, Any]],
    runs_merged: list[str],
) -> dict[str, Any]:
  """Computes aggregate score, per-domain scores, and cost for a task map."""
  pricing = resolve_model_pricing(model_api)
  domain_by_id = {t["id"]: t["domain"] for t in dev_tasks}
  domains = sorted({t["domain"] for t in dev_tasks})

  total_cost = 0.0
  measured_scores: list[float] = []
  all_scores: list[float] = []
  for task in tasks_by_id.values():
    total_cost += compute_cost_usd(
        model_api,
        task["input_tokens"],
        task["output_tokens"],
        task["cache_read_tokens"],
    )
    if task["measured"]:
      measured_scores.append(task["score"])
    all_scores.append(task["score"])

  n_dev = max(1, len(dev_tasks))
  dev_mean_score = sum(
      tasks_by_id[t["id"]]["score"] if t["id"] in tasks_by_id else 0.0
      for t in dev_tasks
  ) / n_dev
  if not all(tid in domain_by_id for tid in tasks_by_id):
    dev_mean_score = sum(all_scores) / max(n_dev, len(all_scores))
  measured_mean = (
      sum(measured_scores) / len(measured_scores) if measured_scores else 0.0
  )

  domain_scores: dict[str, float] = {}
  for dom in domains:
    dom_ids = [t["id"] for t in dev_tasks if t["domain"] == dom]
    domain_scores[dom] = round(
        sum(tasks_by_id[tid]["score"] if tid in tasks_by_id else 0.0 for tid in dom_ids)
        / max(1, len(dom_ids)),
        4,
    )

  n_measured = len(measured_scores)
  return {
      "label": label,
      "model_api": model_api,
      "mean_score": round(dev_mean_score, 4),
      "measured_mean_score": round(measured_mean, 4),
      "total_cost_usd": round(total_cost, 4),
      "avg_cost_per_measured_usd": round(total_cost / max(1, n_measured), 4),
      "n_tasks": len(tasks_by_id),
      "n_measured": n_measured,
      "n_unmeasured": len(dev_tasks) - n_measured,
      "pricing_ref": pricing.pricing_ref,
      "pricing_source": pricing.pricing_source,
      "is_proxy_pricing": pricing.is_proxy,
      "domain_scores": domain_scores,
      "runs_merged": runs_merged,
  }


def summarize_results(
    dev_set_path: pathlib.Path,
    results_paths: list[pathlib.Path],
    out_dir: pathlib.Path,
    mode: str = "model",
    fig3_model: str | None = None,
) -> None:
  """Generates Figure 2 (score vs cost), Figure 3 (dev failure breakdown), and summary JSON."""
  dev_data = yaml.safe_load(dev_set_path.read_text(encoding="utf-8"))
  dev_tasks: list[dict[str, Any]] = dev_data["tasks"]
  domain_by_id = {t["id"]: t["domain"] for t in dev_tasks}

  loaded_runs: list[tuple[str, pathlib.Path, dict[str, Any]]] = []
  for rpath in collect_results_paths(results_paths):
    raw = json.loads(rpath.read_text(encoding="utf-8"))
    run_date = str(raw.get("date") or "")
    loaded_runs.append((run_date, rpath, raw))
  loaded_runs.sort(key=lambda item: (item[0], str(item[1])))

  runs_summary: list[dict[str, Any]] = []
  tasks_by_model: dict[str, dict[str, dict[str, Any]]] = {}
  runs_by_model: dict[str, list[str]] = {}

  for _run_date, rpath, raw in loaded_runs:
    model_api = str(raw.get("model") or raw.get("model_api") or "unknown")
    run_tasks = iter_run_tasks(raw)
    model_bucket = tasks_by_model.setdefault(model_api, {})
    runs_by_model.setdefault(model_api, []).append(rpath.parent.name)
    for task in run_tasks:
      tid = task["id"]
      if _should_replace_task(model_bucket.get(tid), task):
        model_bucket[tid] = task

    if mode == "run":
      run_label = str(
          raw.get("label") or f"{_short_model_label(model_api)} ({rpath.parent.name})"
      )
      per_run_map = {t["id"]: t for t in run_tasks}
      runs_summary.append(
          _build_entry_summary(
              run_label, model_api, per_run_map, dev_tasks, [rpath.parent.name]
          )
      )

  if mode == "model":
    for model_api, deduped in tasks_by_model.items():
      runs_summary.append(
          _build_entry_summary(
              _short_model_label(model_api),
              model_api,
              deduped,
              dev_tasks,
              runs_by_model.get(model_api, []),
          )
      )

  plot_runs = [r for r in runs_summary if r["n_measured"] > 0]
  if plot_runs:
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=200)
    exact_pts = [r for r in plot_runs if not r["is_proxy_pricing"]]
    proxy_pts = [r for r in plot_runs if r["is_proxy_pricing"]]

    if exact_pts:
      ax.scatter(
          [r["avg_cost_per_measured_usd"] for r in exact_pts],
          [r["measured_mean_score"] for r in exact_pts],
          s=85,
          color="#1d4ed8",
          marker="o",
          label="Stage 2 / mapped rate",
          zorder=3,
      )
    if proxy_pts:
      ax.scatter(
          [r["avg_cost_per_measured_usd"] for r in proxy_pts],
          [r["measured_mean_score"] for r in proxy_pts],
          s=85,
          color="#0f766e",
          marker="D",
          label="Local dev (proxy rate)",
          zorder=3,
      )

    sorted_runs = sorted(
        plot_runs,
        key=lambda r: (
            r["avg_cost_per_measured_usd"],
            r["measured_mean_score"],
            r["label"],
        ),
    )
    max_x = max([r["avg_cost_per_measured_usd"] for r in plot_runs] + [0.05])
    max_y = max([r["measured_mean_score"] for r in plot_runs] + [0.05])
    y_top = min(1.05, max_y * 1.35 + 0.015)
    ax.set_xlim(-max_x * 0.08, max_x * 1.35)
    ax.set_ylim(-0.012, y_top)

    offsets = [(10, 14), (10, 32), (10, -14), (10, 48)]
    for idx, r in enumerate(sorted_runs):
      x_val = r["avg_cost_per_measured_usd"]
      y_val = r["measured_mean_score"]
      tag = r["label"]
      if r["n_measured"] < len(dev_tasks):
        tag += f" ({r['n_measured']}/{len(dev_tasks)})"
      if r["is_proxy_pricing"]:
        tag += " [proxy]"
      dx, dy = offsets[idx % len(offsets)]
      ha = "left"
      if x_val > max_x * 0.72:
        dx = -10
        dy = 14 if idx % 2 == 0 else -18
        ha = "right"
      elif y_val <= 0.005 and dy < 0:
        dy = 22
      ax.annotate(
          tag,
          (x_val, y_val),
          textcoords="offset points",
          xytext=(dx, dy),
          ha=ha,
          fontsize=8,
          arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "#9ca3af"},
      )
    ax.set_xlabel("Avg Cost per Measured Task (USD, Stage 2 rates & marked proxy tiers)")
    ax.set_ylabel("Mean Score on Measured Dev Tasks")
    ax.set_title("Score vs. Cost per Measured Task Across Models")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_score_vs_cost.png", dpi=200)
    plt.close(fig)

  selected_model = fig3_model
  if selected_model is None and tasks_by_model:
    selected_model = max(
        tasks_by_model.keys(),
        key=lambda m: (
            sum(1 for t in tasks_by_model[m].values() if t["measured"]),
            sum(t["score"] for t in tasks_by_model[m].values()),
            m,
        ),
    )

  if selected_model and selected_model in tasks_by_model:
    selected_tasks = tasks_by_model[selected_model]
    domains = sorted({t["domain"] for t in dev_tasks})
    pass_counts = []
    partial_counts = []
    zero_counts = []
    unmeasured_counts = []
    for dom in domains:
      dom_ids = [t["id"] for t in dev_tasks if t["domain"] == dom]
      p_cnt = 0
      part_cnt = 0
      z_cnt = 0
      unm_cnt = 0
      for tid in dom_ids:
        entry = selected_tasks.get(tid)
        if entry is None or not entry["measured"]:
          unm_cnt += 1
        elif entry["score"] >= 0.7:
          p_cnt += 1
        elif entry["score"] > 0.0:
          part_cnt += 1
        else:
          z_cnt += 1
      pass_counts.append(p_cnt)
      partial_counts.append(part_cnt)
      zero_counts.append(z_cnt)
      unmeasured_counts.append(unm_cnt)

    n_measured = sum(pass_counts) + sum(partial_counts) + sum(zero_counts)
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=200)
    x = list(range(len(domains)))
    ax.bar(x, pass_counts, label="Strong (>=0.7)", color="#16a34a")
    ax.bar(
        x,
        partial_counts,
        bottom=pass_counts,
        label="Partial (0.01-0.69)",
        color="#f59e0b",
    )
    bottom2 = [p + q for p, q in zip(pass_counts, partial_counts)]
    ax.bar(
        x,
        zero_counts,
        bottom=bottom2,
        label="Zero / Failed (measured)",
        color="#dc2626",
    )
    if sum(unmeasured_counts) > 0:
      bottom3 = [b + z for b, z in zip(bottom2, zero_counts)]
      ax.bar(
          x,
          unmeasured_counts,
          bottom=bottom3,
          label="Unmeasured / Not run",
          color="#9ca3af",
      )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [d.replace(" engineering", "") for d in domains],
        rotation=12,
        ha="right",
    )
    ax.set_ylabel("Dev Tasks (count)")
    ax.set_title(
        f"29-Task Dev-Set Outcome Breakdown by Domain\n"
        f"({_short_model_label(selected_model)}: {n_measured}/{len(dev_tasks)} measured)"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_dev_failures.png", dpi=200)
    plt.close(fig)

  summary_payload = {
      "mode": mode,
      "dev_tasks_total": len(dev_tasks),
      "fig3_model": selected_model,
      "entries": runs_summary,
      "domains_present": sorted(set(domain_by_id.values())),
  }
  summary_path = out_dir / "summary.json"
  summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--dev-set",
      type=pathlib.Path,
      default=pathlib.Path("../ple/eval/dev_set.yaml"),
  )
  parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("figures"))
  parser.add_argument(
      "--mode",
      choices=("model", "run"),
      default="model",
      help="Aggregate & dedupe by (model, task_id) taking latest, or summarize per run file.",
  )
  parser.add_argument(
      "--fig3-model",
      default=None,
      help="Model identifier to plot in Figure 3 (defaults to most measured tasks).",
  )
  parser.add_argument("results", nargs="*", type=pathlib.Path)
  args = parser.parse_args()

  args.out.mkdir(parents=True, exist_ok=True)
  render_architecture_diagram(args.out / "fig1_architecture.png")
  if args.results:
    summarize_results(
        args.dev_set,
        args.results,
        args.out,
        mode=args.mode,
        fig3_model=args.fig3_model,
    )


if __name__ == "__main__":
  main()
