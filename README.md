# SignalForge

SignalForge turns a company domain into a JSON record with source URLs and verbatim evidence. It crawls first-party pages, extracts public emails deterministically, and rejects LLM claims without a matching source quote. Confidence comes from retained evidence and crawl coverage.

[Inspect the submission JSON](output/output.json) · [Read the measured evaluation](EVALUATION_REPORT.md)

The optimized live run extracted 24 pages and populated **15 of 21** documented field categories. A separate evidence review brought the submission to **18 of 21** with zero additional provider calls. Compared with the live baseline, the optimized run used **26% fewer tokens**.

## Quickstart

Use Python 3.11 or newer. Live runs need internet access. Open a shell at the repository root.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m playwright install chromium
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Use `.\.venv\Scripts\python.exe` from PowerShell for the commands below, or activate the environment with `.\.venv\Scripts\Activate.ps1`.

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m playwright install chromium
[ -e .env ] || cp .env.example .env
```

If Chromium needs system libraries on a supported Linux distribution, use `python -m playwright install --with-deps chromium`.

## Evaluator instructions

1. Inspect the [submission JSON](output/output.json) and [evaluation report](EVALUATION_REPORT.md) without API credentials.
2. To reproduce the live extraction, enter **your own** `GROQ_API_KEY` in the Git-ignored `.env`. The default Groq model is `openai/gpt-oss-120b`. Replace any explicit retired model in an older local `.env` or use `--model openai/gpt-oss-120b`. [Groq model deprecations](https://console.groq.com/docs/deprecations)
3. Enable optional profile search with your own `TAVILY_API_KEY` and `ENABLE_SEARCH=true`. Set both token prices from your provider if you want cost estimates. Keep credentials in `.env`.
4. Write reproduction output to a separate file.

```text
python -m app.main --domains postman.com supabase.com vapi.ai --model openai/gpt-oss-120b --output output/evaluator.json
```

On a low-quota account, try `MAX_CONTEXT_CHARS=14000`, `MAX_CONTENT_CHARS_PER_PAGE=3500`, and `MAX_CONCURRENT_DOMAINS=1` in `.env`. If quota pressure persists, run each domain separately and allow the provider window to reset. Site content and model outputs can change between runs. Use `--no-llm` for a crawl-only smoke test without a key.

## Architecture

```mermaid
flowchart TD
    CLI[CLI and configuration] --> Crawl[Bounded first-party crawl]
    Crawl --> Browser[Playwright or guarded HTTP fallback]
    Browser --> Content[Clean text and discover links]
    Content --> Email[Deterministic public emails]
    Content --> LLM[Source-labelled context and structured LLM]
    LLM --> Verify[Exact quote and source validation]
    Email --> Verify
    Verify --> JSON[Confidence and evidence-backed JSON]
    Verify -. Optional lookup .-> Search[Tavily profile corroboration]
    Search --> JSON[Confidence and evidence-backed JSON]
```

The crawler checks public destinations, redirects, robots rules and page limits. Source-labelled context is deduplicated and divided across pages so one long page cannot consume the whole prompt. Leadership and LinkedIn claims need person-specific evidence. The exporter records provider-reported usage and estimates cost only when both token prices are configured.

## Measured results

| Domain | Verified fields of 7, baseline → final | Confidence, baseline → final | Pages extracted | Optimized live latency | Tokens | Estimated USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Postman | 3 → 7 | 0.66 → 1.00 | 8/8 | 22.215 s | 5,181 | 0.00234205 |
| Supabase | 3 → 6 | 0.44 → 1.00 | 8/8 | 62.392 s | 5,007 | 0.00204485 |
| Vapi | 4 → 5 | 0.72 → 0.90 | 8/8 | 58.316 s | 5,070 | 0.00210934 |

The optimized run used real Chromium and Groq. The submission includes a subsequent review of three first-party pages to verify the missing name and overviews. That review made zero Groq or Tavily requests. The JSON preserves the live run’s timestamp, timings, usage, and estimated costs. See the [evaluation report](EVALUATION_REPORT.md) for phase boundaries and remaining gaps.

## Failure handling and limits

Fetch errors stay attached to the affected pages. Timeouts, redirect limits and bounded provider retries keep failures local. The HTTP fallback can extract static content when Chromium fails, and records indicate which path ran. Unsupported fields remain empty.

Supabase’s LinkedIn and Vapi’s leadership and LinkedIn remain unverified in the sample. Confidence does not score every field independently. DNS checks are preflight checks. Deployments that accept arbitrary targets also need network egress controls.

## Checks

```text
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
git diff --check
```

The tests run without paid APIs. See the [engineering report](ENGINEERING_REPORT.md) for design choices, failure handling, and safety limits.

