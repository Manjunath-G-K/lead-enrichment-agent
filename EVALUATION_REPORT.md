# SignalForge evaluation

## Submission result

[output/output.json](output/output.json) contains the strongest audited result. The original live baseline and optimized live result are preserved locally as the Git-ignored `output/assessment-baseline.json` and `output/assessment-final-candidate.json`. The submission starts with the optimized live result and adds three claims from a separate first-party evidence review. Its generation timestamp, crawl statistics, latency, token counts, and cost remain those of the optimized live run.

Coverage counts seven documented categories per company: name, two-sentence overview, ICP, products/services, public email, named leadership with a role, and person-specific LinkedIn. This is an audit against the repository’s documented contract. The official assessment rubric was unavailable.

| Domain | Verified fields, baseline → optimized → submission | Confidence, baseline → optimized → submission | Live elapsed, baseline → optimized | Live input/output tokens, baseline → optimized | Live estimated USD, baseline → optimized |
| --- | ---: | ---: | ---: | ---: | ---: |
| Postman | 3 → 5 → 7 | 0.66 → 0.76 → 1.00 | 26.831 → 22.215 s | 3,866/2,134 → 3,517/1,664 | $0.00279092 → $0.00234205 |
| Supabase | 3 → 5 → 6 | 0.44 → 0.76 → 1.00 | 120.827 → 62.392 s | 7,848/2,024 → 3,974/1,033 | $0.00402688 → $0.00204485 |
| Vapi | 4 → 5 → 5 | 0.72 → 0.90 → 0.90 | 60.456 → 58.316 s | 3,720/926 → 3,922/1,148 | $0.00188506 → $0.00210934 |
| Total | 10/21 → 15/21 → 18/21 | — | 208.406 → 143.204 s | 15,434/5,084 → 11,413/3,845 | $0.00870286 → $0.00649624 |

Each live run used Chromium and extracted eight pages per domain. Elapsed times include provider quota pacing and retries. Groq reported the token counts, and the cost estimates use [Groq list rates](https://console.groq.com/docs/models). The evidence review took **2.067 seconds** and made **zero LLM or Tavily requests**. Its latency is separate from the live measurements.

## Evidence and validation

- **Postman** now has a supported company name and two-sentence overview from its [About page](https://www.postman.com/company/about-postman/). The optimized run had already verified three executives and their profile links on [Postman’s own press page](https://www.postman.com/company/press-media/).
- **Supabase** now has a two-sentence overview from its [agency solution page](https://supabase.com/solutions/agencies) and [homepage](https://supabase.com/). Its baseline 0.44 reflected full crawl and source coverage plus email and leadership, with no overview, ICP, or products retained. The optimized run added an agency ICP and seven products and retained Tracy Lane’s General Counsel role. Tavily found no qualifying profile for that person.
- **Vapi** retains a first-party overview, two audiences, three offerings, and three public emails. Its leadership and LinkedIn fields remain empty.

The optimized model output lacked an accepted Postman name citation and accepted Postman and Supabase overviews. For the review, the same guarded HTTP crawler re-fetched three URLs that the optimized live run had already visited. The cleaned visible HTML preserved a Supabase passage omitted by automatic extraction. Both overview sentences still had to pass exact quote and URL checks. A verified first-party self-description can now support a proposed company name without a duplicate citation when it explicitly names the brand, the brand matches the input domain, and the source is a homepage or company page. Regression tests reject a partial brand match and a customer-story source. No company-specific rules were added.

## Failure handling and limitations

- The crawler bounds page count, redirects, responses and timeouts. It checks DNS and robots policy, isolates browser tabs, and reports per-page failures. The HTTP fallback cannot render JavaScript. Hosted use with untrusted domains still needs outbound network restrictions because DNS validation is a preflight check.
- Groq request-size and rate-limit errors surfaced in earlier attempts. The measured optimized run used a smaller context and paced requests for the account's quota. The client keeps a bounded retry budget, honors supported `Retry-After` values, and retains provider-reported usage from discarded responses when available.
- The selected live run had no recorded per-domain errors. A successful run can still have missing fields. The unchanged confidence formula can reach 1.00 with a LinkedIn field missing because LinkedIn has no separate weight. It measures retained evidence and crawl coverage and should be read alongside the field count.
- The submission is a reviewed snapshot. Reproduction with different page content, model output, provider quotas, or prices may yield different results. Missing profiles and personnel were left blank.

## Verification

- **89 pytest tests passed** on Python 3.13.7 after a fresh requirements install. Ruff lint and formatting checks and both unstaged and staged `git diff --check` passed. The delivery check made no provider calls.
- `.env` remains Git-ignored. The pre-delivery secret scan checked repository files, staged Git objects, and three preserved output snapshots. It found zero matches for either configured key or the scanned credential patterns. Pattern scans cannot rule out every kind of secret.
