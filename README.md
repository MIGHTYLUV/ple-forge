# ple-forge

Autonomous physical-engineering agent harness for the [Google - Agent Harness on Physical-Engineering's Last Exam](https://www.kaggle.com/competitions/physical-engineerings-last-exam/overview) competition.

## Architecture

- `submission.yaml`: Configures `ple-forge` targeting `google-cloud/gemini-4-neon` (OpenAI-compatible transport supports all 11 `google-cloud/*` models).
- `serve.py` + `harness_utils.py`: WebSocket server over `taskbridge.py` implementing:
  - Fast single-loop execution on short probe tasks (`agent_timeout_sec <= 900`).
  - Planner -> Worker -> Deterministic Deliverable Audit -> Fresh-Context Independent Verifier -> Fix loop (`MAX_FIX_ROUNDS=2`) on 6-hour engineering tasks.
  - Streaming Chat Completions and Responses API transport, automatic HTTP 400 recovery (`use_responses`, `drop_vision`, `use_max_tokens`, `drop_effort`, `shrink_output`, `compact`), Claude prompt-cache markers, paged `read_file`, and multimodal `inspect_image`.
- `tests/test_harness.py`: Offline unit tests and end-to-end WebSocket protocol tests.
- `scripts/analyze_run.py`: Generates Kaggle Writeup figures and fixed-price Pareto cost summaries from `eval/run.py` results.

## Local Verification (Windows / Python)

```powershell
python -m pytest -v tests/test_harness.py
python scripts/analyze_run.py --dev-set ..\ple\eval\dev_set.yaml --out figures
```

## Full Container Check & 29-Task Dev Run (WSL2 / Linux with Docker + `uv`)

`google-research/ple` requires Linux/WSL2 (`fcntl`), Docker, `uv`, `harbor==0.20.0`, `HF_TOKEN` (dataset `google/physical-engineerings-last-exam`), and model/judge credentials in `local.env`:

```bash
uv tool install harbor==0.20.0 --with websockets
cd ple
uv run python -m kit check ../ple-harness --cancel-test --env-file local.env
uv run python eval/run.py ../ple-harness --env-file local.env
uv run python -m kit artifacts ../ple-harness
uv run python eval/run.py --artifacts ../ple-harness --env-file local.env
```
