# Engineering report

## Design decisions

- **Bounded discovery.** Playwright handles rendered pages and guarded HTTP handles static fallback. A two-hop frontier, page limits, and page-type diversity preserve useful sources without an unrestricted crawl.
- **Budgeted context.** Cleaning removes boilerplate, identical pages are deduplicated, and the context budget is shared across sources. Explicit leadership passages get priority. The LLM returns structured JSON through a bounded request and repair path.
- **Evidence validation.** Website text is untrusted input. The verifier checks the source URL and quoted text against retrieved pages. Two independently verified sentences can form an overview. Public email extraction is deterministic, and a LinkedIn result can only supplement a person already supported by first-party evidence.
- **Measured scoring and cost.** Confidence combines retained evidence and crawl coverage with failure penalties. It does not depend on an LLM score. Usage comes from provider reports. Cost is a configurable estimate, and missing usage or prices remain unset.

## Failure handling and security

Navigation and resource destinations are screened for public HTTP(S) access. Server navigation redirects are handled one hop at a time. Browser resource redirects, WebSockets, and service workers are blocked. Timeouts, redirect limits, per-page errors, tab isolation, and bounded provider retries limit the impact of failures. HTTP fallback cannot render JavaScript. Destination checks are DNS preflight checks. A deployment accepting untrusted targets also needs network egress controls. [Playwright Route API](https://playwright.dev/python/docs/api/class-route#route-fetch)

API keys come from the evaluator’s local environment. The committed template contains empty key fields, provider keys are omitted from settings representations, and environment and log files are ignored. CI exercises deterministic tests and Ruff without provider keys or live requests.

## Evidence and reproducibility

The [submission JSON](output/output.json) combines the 24-page optimized live run with a labeled post-run review of three of its first-party pages. That review completed three verified fields without additional model or search calls. The original run metrics remain intact. See the [evaluation report](EVALUATION_REPORT.md) for the comparison, outstanding evidence gaps, and credential-audit scope.

The [README quickstart](README.md#quickstart) uses the project requirements and a locally installed Chromium. The [CI workflow](.github/workflows/ci.yml) runs the unit suite on Python 3.11 and 3.13 and runs lint and formatting checks separately.
