# SignalForge Engineering Report

## Implemented features

- Bounded Playwright crawler with HTTPS-first navigation, meaningful-content waits, robots.txt checks, safe redirects, public-DNS validation, retries, page limits and HTTP fallback.
- Ranked internal discovery for company, about, team, leadership, product, pricing, customers and contact pages while excluding login, careers, blog archives and irrelevant assets.
- Trafilatura-first content cleaning with BeautifulSoup fallback, duplicate-page suppression, source-labelled context and content limits.
- Deterministic public email extraction from visible text and `mailto:` links with source URLs and false-positive filtering.
- OpenAI-compatible/Groq structured extraction with a prompt-injection-resistant system prompt, strict Pydantic validation and one repair retry.
- Claim sanitization that requires retrieved page URLs and traceable supporting quotes before retaining model claims.
- Evidence-based confidence scoring independent of model self-confidence.
- Optional Tavily search hints that can attach LinkedIn URLs only to already-supported first-party leadership names, with `source_type="search"` evidence.
- Per-domain failure isolation, structured logs, measured crawl/LLM durations, page statistics, token usage and configurable cost estimates.
- CLI flags for domains, page limit, timeout, output path, no-LLM mode, model override and verbose logging.
- Pytest coverage for normalization, discovery, cleaning, email extraction, schemas, scoring, crawler timeout/404 handling, malformed/API-failed LLM responses, prompt injection and partial batches.

## Architecture decisions

SignalForge uses one explicit orchestrated pipeline instead of a multi-agent framework. This keeps the crawl bounded, makes evidence validation auditable, and avoids introducing a queue, database or frontend for a single CLI workflow. Browser automation is used for rendered content, while the HTTP fallback preserves useful static-page behavior when Chromium cannot launch.

## Verification status

- Static repository audit completed.
- No source/test line exceeds the configured 120-character Ruff limit.
- `.env` is not present and `.gitignore` ignores it.
- `py -0p` reports only Python 3.13 at `C:\Users\manju\AppData\Local\Programs\Python\Python313\python.exe`; that executable returns `Access is denied`.
- `where.exe python` finds nothing; `where.exe py` finds `C:\Windows\py.exe`.
- `py -3.12 -m venv .venv` reports `No suitable Python runtime found`.
- `PYLAUNCHER_ALLOW_INSTALL=1 py -3.12 --version` only opened the Microsoft Store; no runtime became available before the attempt was stopped.
- A local official Python 3.11.9 installer was attempted in `D:\SignalForge\.python311`; it exited with code 5 because the sandbox could not resolve `LocalAppDataFolder`. The installer target and diagnostic log were removed afterward; existing installations were not touched.
- An all-users installation retry exited with code 322 (`0x142`, elevation/cancellation) and did not install a runtime.
- `python -m compileall app tests`, `ruff check .`, `pytest -q`, `python -m app.main --help`, and the requested no-LLM CLI command could not start because `python`, `ruff`, and `pytest` are not on `PATH`. The equivalent `py -3.13 -m compileall app tests` was blocked by the Python executable ACL.
- HTTPS connectivity probes to `postman.com`, `supabase.com` and `vapi.ai` failed with `Unable to connect to the remote server` from this sandbox.
- `GROQ_API_KEY` and `TAVILY_API_KEY` are not configured, and no `.env` file is present.
- No live `output/output.json` is committed because there was no executable Python runtime or network access. This avoids fabricating crawl, token or cost metrics.

## Commands

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m playwright install chromium
Copy-Item .env.example .env
python -m app.main --domains postman.com supabase.com vapi.ai
python -m app.main --domains postman.com supabase.com vapi.ai --no-llm
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

## Suggested 2-3 minute Loom sequence

1. Show the architecture diagram and explain why the crawler is bounded and evidence-first.
2. Run `--no-llm` for two safe demo domains or a local mocked test fixture; point out page stats, deterministic emails, partial status and confidence reasoning.
3. Show the LLM prompt boundary, Pydantic output models, quote/source sanitization and the malformed-response retry test.
4. Show the per-domain failure isolation test and final JSON shape, then briefly mention configurable token/cost reporting and known access limitations.
