# [PLE-Forge]: Verification-First Engineering Agent Harness

**Repository:** `<YOUR_GITHUB_REPO_URL>`
**Commit SHA:** `<40-CHAR git rev-parse HEAD SHA>`
**Target Stage 2 Model:** `google-cloud/gemini-4-neon`
**Local Dev Model / Judge Setup:** `[STATE EXACT DEV MODEL AND JUDGE_MODEL USED TO GENERATE artifacts/]`

---

## Headline Finding

[PENDING EMPIRICAL DEV RUN: State your measured 29-task dev score gain, cost change, and primary failure reduction here once `eval/run.py` completes, e.g., "Separating planning, deterministic deliverable auditing, and fresh-context verification raised our 29-task dev score from A to B while keeping per-task token cost at $X."]

## 1. Architecture Overview (Figure 1)

Physical engineering tasks span seven-sheet CAD packages, geotechnical logs, IFC4 models, and multi-app Nextcloud/MCP workflows over 6-hour horizons. A single flat tool loop routinely drops unit conversions, leaves deliverables at the wrong path, or quits early without validating hard constraints.

`ple-forge` routes each long-horizon task through four stages (`serve.py`, `harness_utils.py`):

1. **Read-Only Reconnaissance & Planner (`PLAN_SHARE=0.08`):** Inspects the working directory, project files, and MCP tools without modifying `workdir`. Extracts exact deliverable paths, formats, governing codes, unit systems, and hard constraints into an explicit engineering plan.
2. **Execution Worker (`CHECK_SHARE=0.20` reserve):** Runs Python calculations and solvers in `/tmp`, inspects drawings visually via `inspect_image` (with automatic fallback for text-only endpoints), writes deliverables early, and compacts stale tool outputs at `COMPACT_AT_TOKENS=180000`.
3. **Deterministic File Audit:** Before subjective review, runs a read-only Python verification script inside the task container to confirm that candidate deliverable paths exist, are non-empty, and pass structural checks (ZIP CRC integrity, Python AST syntax, JSON parsing, ISO-10303 IFC headers).
4. **Fresh-Context Independent Verifier (`MAX_FIX_ROUNDS=2`):** Starts with a clean context containing only the task instruction, the engineering plan, the deterministic file audit, and the worker summary. Recomputes key values and checks hard constraints; returns `PASS` or numbered gaps sent back to the worker.

Short probe tasks (`agent_timeout_sec <= 900`, such as `kit check` smoke and MCP checks) bypass multi-role overhead and run a single fast loop without creating scratch files inside `workdir`.

*(Insert `figures/fig1_architecture.png` as Figure 1 and Media Gallery cover image.)*

## 2. Insight, Failure Analysis, and Controlled Ablations (Figure 3)

*(Insert `figures/fig3_dev_failures.png` showing the 29-task dev-set failure breakdown across Structural, Civil, Electrical, and Mechanical engineering.)*

| Configuration | Model | Mean Dev Score (29) | Avg Cost / Task (USD) | Key Failure Shift |
|---|---|---|---|---|
| Baseline (single loop) | `[MODEL]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| + Paged read & `inspect_image` | `[MODEL]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| + Planner + File Audit + Verifier | `[MODEL]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| + Context compaction & cache tuning | `[MODEL]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

- **What helped:** `[Document measured delta per ablation from eval/run.py runs]`
- **What failed or plateaued:** `[Document at least one hypothesis that did not improve score or hurt cost]`

## 3. Engineering Reasoning Walkthrough

[PENDING EMPIRICAL DEV RUN: Walk through one concrete dev task (for example, `data-hall-mep-routing` or `foundation-strategy`), comparing your agent's tool trajectory step by step against a licensed engineer's workflow: where its reasoning held up, where it took shortcuts, and which verification step caught a real constraint or unit error.]

## 4. Cross-Model Generalizability

We evaluate the identical harness across at least two distinct model families on all 29 public dev tasks:

| `model_api` | Mean Dev Score | Structural (4) | Civil (9) | Electrical (9) | Mechanical (7) | Total Dev Cost (USD) |
|---|---|---|---|---|---|---|
| `google-cloud/gemini-4-neon` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `[SECOND MODEL, e.g. claude-opus-5-5 or gemini-4-hydrogen]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

- **Model-invariant gains:** `[Which harness mechanisms helped every tested model]`
- **Model-specific behavior:** `[Where vision support, context compaction, or thinking budgets differed across models]`

## 5. Efficiency and Scaling (Figure 2)

*(Insert `figures/fig2_score_vs_cost.png` plotting dev-set score against token cost using fixed Google Cloud Model Garden pricing.)*

- **Prompt caching and context cap:** Marking system and recent turns (`cache_control` for Claude) and leveraging Gemini's automatic prefix caching cuts repeated input token costs by up to 20x ($0.15/1M cached vs. $3.00/1M uncached on Gemini 4 Neon). Compacting stale tool outputs keeps context growth bounded over 6-hour runs.
- **Scaling plateau and remaining headroom:** `[Mark the compute/fix-round plateau observed in your ablations and estimate remaining headroom on hard-constraint checks vs. rubric tasks.]`
