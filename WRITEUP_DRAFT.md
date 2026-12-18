# PLE-Forge: Verification-First Engineering Agent Harness

**Repository:** `<YOUR_GITHUB_REPO_URL>`
**Commit SHA:** `<40-CHAR git rev-parse HEAD SHA>`
**Target Stage 2 Model:** `google-cloud/gemini-4-neon`
**Local Dev Model / Judge Setup:** `gemini/gemini-3.5-flash-lite` and `gemini/gemini-3.1-flash-lite` (plus local pilot checks on `gemini/gemini-4-hydrogen` and `gemini/gemma-4-26b-a4b-it`); local dev runs graded by `eval/run.py` deterministic verifiers (`checks` subset, no LLM judge calls required).

---

## Headline Finding

Separating read-only engineering reconnaissance, deterministic deliverable auditing (ZIP/XLSX schema matching, `NaN`/`Infinity` cell scanning, and IFC STEP/geometry validation), and fresh-context verification lifted our `gemini/gemini-3.5-flash-lite` dev performance from `0.000` on early baseline runs (`wind-diaphragm-shear`, `data-center-site-model`) to a `0.1305` batch mean across `heat-rejection-life-cycle-cost` (`0.1571`), `data-hall-device-takeoff` (`0.1565`), and `cooling-water-flush-plan` (`0.0778`) with `7` of `29` dev tasks verified in `artifacts/`. Prompt prefix caching (`77%` to `87%` cached input tokens) and compaction at `180,000` tokens kept per-task proxy cost around `$0.09` to `$0.23` across 6-hour task limits.

## 1. Architecture Overview (Figure 1)

Physical engineering deliverables span multi-sheet workbooks, CAD schedules, IFC4 building models, and multi-document criteria packages. Unstructured single-loop agents frequently emit missing template columns, `Infinity` spreadsheet cells, unverified register claims, or dangling IFC geometry references before quitting early.

`ple-forge` splits every long-horizon task (`agent_timeout_sec > 900`) into four stages in `serve.py` and `harness_utils.py`:

1. Read-only Reconnaissance and Planner (`PLAN_SHARE=0.08`): Inspects `workdir` and MCP tools without modifying files. Records exact deliverable paths, template schemas, governing standards, unit systems, and workspace checker scripts (`oracle_client.py`, `check*.py`, `validat*.py`).
2. Execution Worker (`CHECK_SHARE=0.20` reserve): Writes Python solvers in `/tmp`, renders CAD/PDF sheets to PNG for `inspect_image` (with automatic text fallback on text-only endpoints), packages deliverables via real libraries (`openpyxl`, `ezdxf`, `ifcopenshell`), and compacts old tool outputs at `COMPACT_AT_TOKENS=180000`.
3. Deterministic File Audit: Runs a read-only container check (`build_audit_command`) verifying archive CRC integrity, `.xlsx` sheet names and column headers against workspace templates, absence of `NaN`/`Infinity`/`#REF!` cells, Python AST syntax, JSON validity, defined IFC STEP `#id` references, `ifcopenshell` tessellation where installed, and workspace validator discovery.
4. Fresh-Context Verifier (`MAX_FIX_ROUNDS=2`): Reviews only the instruction, engineering plan, deterministic file audit, and worker summary, then returns `PASS` or numbered gaps for targeted repair.

Short probe tasks (`<= 900s`, such as `kit check` smoke and MCP checks) run a single lightweight loop directly.

*(Media Gallery Cover & Figure 1: `figures/fig1_architecture.png`)*

## 2. Insight, Failure Analysis, and Controlled Ablations (Figure 2 & Figure 3)

| Harness Version / Change | Model | Task | Score | Cost (USD, proxy) | Observed Failure or Shift |
|---|---|---|---|---|---|
| `v1` baseline loop + basic audit | `gemini-3.5-flash-lite` | `wind-diaphragm-shear` | `0.0000` | `$0.2073` | `installed_cost: Infinity`; register precision `0.407 < 0.6` (`voided`) |
| `v1` baseline loop + basic audit | `gemini-3.5-flash-lite` | `data-center-site-model` | `0.0000` | `$0.2319` | `SCHEMA_INVALID`: dangling graph endpoint `UTILITY` |
| `v3` IFC regex + retry backoff | `gemini-3.5-flash-lite` | `data-center-site-model` | `0.0000` | `$0.1882` | Graph fixed; `EXTRACTION_FAILED` from missing `#` in `(19)` |
| `v6` evidence rule + checker listing | `gemini-3.1-flash-lite` | `roof-deck-design` | `0.0286` | `$0.1988` | Register precision rose to `1.0` (`0` wrong rows); `cost: Infinity` remained |
| `v6` before ZIP/XLSX schema audit | `gemini-3.1-flash-lite` | `mv-conveyance-study` | `0.0000` | `$0.0854` | `verifier[2]` returned `PASS`, yet grader hit `parse_ok: false` |
| `v7` + ZIP/XLSX template & NaN audit | `gemini-3.1-flash-lite` | `mv-conveyance-study` | `0.0110` | `$0.0905` | Template column check fixed parsing (`parse_ok: true`, `477s`) |
| `v7` + 5xx retry cap (`27m`) | `gemini-3.5-flash-lite` | `heat-rejection-life-cycle-cost` | `0.1571` | `$0.1678` | Valid DXF/XLSX/CSV/MD package (`valid: 1.0`, `1974s`) |
| `v7` + 5xx retry cap (`27m`) | `gemini-3.5-flash-lite` | `data-hall-device-takeoff` | `0.1565` | `$0.1334` | Valid BOM/takeoff package (`valid: 1.0`, `4009s`) |
| `v7` + 5xx retry cap (`27m`) | `gemini-3.5-flash-lite` | `cooling-water-flush-plan` | `0.0778` | `$0.1379` | Valid flush schedule & `resources.json` (`valid: 1.0`, `1849s`) |

What improved outcomes measurably: Requiring source-backed register evidence lifted `register_precision` from `0.407` (`16` wrong rows on `wind-diaphragm-shear`) to `1.0` (`0` wrong rows on `roof-deck-design`). Adding automated `.zip` and `.xlsx` template column auditing caught a false `PASS` on `mv-conveyance-study` where the verifier checked file existence while four sheets missed required headers, raising `parse_ok` from `false` to `true` (`0.0000` to `0.0110`). Extending `RETRY_WAITS` to ~27 minutes for `5xx` outages while capping `429` retries at 7 attempts prevented late-run crashes during transient API demand spikes.

What failed or plateaued: On `data-center-site-model`, `gemini-3.1-flash-lite` ignored `oracle_client.py`, wrote STEP text manually instead of using `ifcopenshell`, and in one fix round edited `GrossFloorAreaM2` metadata to `7200` without resizing building geometry (`measured 9000 m2`, causing `gfa_mismatch`). Free Tier quota walls also blocked two larger models early (`gemini-4-hydrogen` stopped at 20 requests/day; `gemma-4-26b-a4b-it` hit a 16,000 input tokens/minute ceiling).

*(Insert `figures/fig3_dev_failures.png` as Figure 3: 29-task dev failure breakdown across the four disciplines, showing `5/29` measured on `gemini-3.5-flash-lite` and `24/29` unmeasured under local Free Tier caps.)*

## 3. Engineering Reasoning Walkthrough

On `heat-rejection-life-cycle-cost` (`gemini/gemini-3.5-flash-lite`, `0.1571` score, `1974s`), the task asks for a 95% condenser-water heat rejection replacement package across three plants (`CUP`, `ANNEX`, `LAB`).

A licensed mechanical engineer first reconciles design-criteria memos against electrical panel spare capacity and federal life-cycle cost rules before sizing towers or drafting CAD schedules. Our Planner phase mirrored this sequence: it parsed `task.md`, five `.docx` criteria memos (`DC-02`, `EC-01`, `WT-01`, `PW-LTR-014`, `UT-01`), load and panel schedules (`M-603`, `E-601`, `M-601`), chiller/drift vendor PDFs (`VD-03`, `VD-04`), and `NISTIR85-3273-40 - V2.xlsx` discount and escalation tables before writing outputs.

In execution, the Worker wrote Python calculations in `/tmp` to evaluate motor kW (`hp * 0.7457 / (eff * vfd_eff)`), 45 annual operating bins (`8,760` hours), `SATURATED-EXIT` water balance, and 25-year present-value life-cycle costs, then generated `CT_SCHEDULE_CUP/ANNEX/LAB.dxf` via `ezdxf`, `CT_CALC_*.xlsx` via `openpyxl`, `constraint_register.csv` (19 criteria rows), and `design_basis.md` inside `submission.zip`. `audit[1]` and `verifier[1]` verified archive entries, workbook sheets, and consistency, producing `valid: 1.0`. However, `hard_pass_rate` remained `0.0`: Flash-Lite satisfied format schemas and register rules yet missed at least one quantitative hard bound across the three plants.

## 4. Cross-Model Generalizability

All dev runs were executed identically across models under Google AI Studio Free Tier limits (`scripts/analyze_run.py` maps Stage 2 rates where available and marks proxy rates clearly).

| `model_api` | Measured Tasks | Mean (Measured) | Lower Bound (29) | Avg Cost / Measured Task | Primary Failure / Bottleneck |
|---|---|---|---|---|---|
| `gemini/gemini-3.5-flash-lite` | `5/29` | `0.0783` | `0.0135` | `$0.1328` [proxy] | Hard-constraint accuracy (`heat-rejection` `0.1571`, `takeoff` `0.1565`) |
| `gemini/gemini-3.1-flash-lite` | `5/29` | `0.0079` | `0.0014` | `$0.0936` [proxy] | Shortcuts (`gfa_mismatch`, skipped checkers); `500` RPD Free Tier cap |
| `gemini/gemini-4-hydrogen` | `1/29` | `0.0000` | `0.0000` | `$0.0364` (mapped) | Stopped at `618s` on `20` requests/day Free Tier limit |
| `gemini/gemma-4-26b-a4b-it` | `1/29` | `0.0000` | `0.0000` | `$0.0040` [proxy] | Stopped at `2170s` on `16,000` input TPM Free Tier limit |

What generalized across models: Separating `audit[1]` deterministic file checks from the LLM verifier caught broken deliverables cleanly on both Flash-Lite models, and paged `read_file` plus `/tmp` Python scripting kept token footprints manageable across all models.

Model-specific behavior: `gemini-3.5-flash-lite` completed multi-plant spreadsheets and CAD schedules more reliably than `gemini-3.1-flash-lite` (`0.1571` vs `0.0000` on `heat-rejection-life-cycle-cost`) at higher average token volume (`$0.1328` vs `$0.0936` per measured task). Meanwhile `gemma-4-26b-a4b-it` emitted `<thought>` blocks (requiring our `visible()` tag stripper) and saturated Free Tier input TPM immediately once project files exceeded `16k` tokens. We target `google-cloud/gemini-4-neon` in `submission.yaml` for Stage 2 to pair this verified pipeline with frontier reasoning on sponsored endpoints.

## 5. Efficiency and Scaling (Figure 2)

*(Insert `figures/fig2_score_vs_cost.png` as Figure 2: Score vs. average cost per measured task across tested models, distinguishing exact Stage 2 rates from local proxy tiers.)*

Two design choices drove cost efficiency across multi-turn engineering runs. First, preserving stable system and plan prefixes enabled automatic Gemini prefix caching (`82%` to `87%` cache hit rates on completed `v7` runs, e.g., `3.93M` cached of `4.55M` input tokens on `heat-rejection-life-cycle-cost`), while `COMPACT_AT_TOKENS=180000` pruned stale tool outputs before hitting context errors. Second, bounding `PLAN_SHARE=0.08`, `CHECK_SHARE=0.20`, and `MAX_FIX_ROUNDS=2` kept single-task runtime to `8` to `67` minutes (`477s` to `4009s`), well under the `21,600s` container ceiling. On Flash-Lite models, accuracy plateaus around `0.157` even when `valid=1.0`, showing that remaining headroom on Stage 2 lies primarily in frontier constraint solving rather than harness formatting.
