"""Explainable confidence scoring based on observed evidence, not model opinion."""

from __future__ import annotations

from dataclasses import dataclass

from .schemas import Evidence


@dataclass(frozen=True, slots=True)
class ConfidenceResult:
    """A bounded score and its human-readable explanation."""

    score: float
    reason: str


def _has_evidence(evidence: list[Evidence], field_names: set[str]) -> bool:
    return any(item.field_name in field_names and item.source_url and item.supporting_quote for item in evidence)


def calculate_confidence(
    *,
    company_overview: str | None,
    target_audience: list[str],
    products_and_services: list[str],
    contact_emails: list[str],
    team_members: list[object],
    sources: list[Evidence],
    pages_attempted: int,
    pages_succeeded: int,
    pages_failed: int,
    errors: list[str],
) -> ConfidenceResult:
    """Calculate quality confidence from completeness, source coverage and crawl health.

    The score is intentionally conservative: a valid JSON response with no
    traceable page evidence cannot produce a high score.
    """

    overview_supported = bool(company_overview) and _has_evidence(sources, {"company_overview"})
    audience_supported = bool(target_audience) and _has_evidence(sources, {"target_audience"})
    products_supported = bool(products_and_services) and _has_evidence(sources, {"products_and_services"})
    contact_supported = bool(contact_emails) and _has_evidence(sources, {"contact_emails"})
    leadership_supported = bool(team_members) and _has_evidence(sources, {"team_members", "team_member"})

    crawl_coverage = (pages_succeeded / pages_attempted) if pages_attempted else 0.0
    if sources:
        valid_source_weight = sum(
            (1.0 if item.source_type == "website" else 0.5)
            for item in sources
            if item.source_url and item.supporting_quote
        )
        evidence_coverage = valid_source_weight / len(sources)
    else:
        evidence_coverage = 0.0

    raw_score = (
        0.24 * float(overview_supported)
        + 0.18 * float(audience_supported)
        + 0.14 * float(products_supported)
        + 0.10 * float(contact_supported)
        + 0.10 * float(leadership_supported)
        + 0.14 * crawl_coverage
        + 0.10 * evidence_coverage
    )
    if pages_attempted == 0:
        raw_score = 0.0
    failure_rate = pages_failed / pages_attempted if pages_attempted else 1.0
    penalty = min(0.22, failure_rate * 0.18)
    if any("llm" in error.lower() or "api" in error.lower() for error in errors):
        penalty += 0.04
    major_error_count = sum(
        any(marker in error.lower() for marker in ("browser", "playwright", "dns", "timeout", "blocked"))
        for error in errors
    )
    penalty += min(0.12, major_error_count * 0.03)
    score = round(max(0.0, min(1.0, raw_score - penalty)), 3)

    supported = [
        label
        for label, present in (
            ("overview", overview_supported),
            ("target audience", audience_supported),
            ("products/services", products_supported),
            ("contact email", contact_supported),
            ("leadership", leadership_supported),
        )
        if present
    ]
    missing = [
        label
        for label, present in (
            ("overview", overview_supported),
            ("target audience", audience_supported),
            ("products/services", products_supported),
            ("contact email", contact_supported),
            ("leadership", leadership_supported),
        )
        if not present
    ]
    support_text = ", ".join(supported) if supported else "no major fields"
    missing_text = ", ".join(missing) if missing else "none"
    reason = (
        f"Score {score:.3f} from {pages_succeeded}/{pages_attempted} successful pages; "
        f"supported: {support_text}; missing or unsupported: {missing_text}; "
        f"{len(sources)} evidence item(s) retained."
    )
    return ConfidenceResult(score=score, reason=reason[:500])
