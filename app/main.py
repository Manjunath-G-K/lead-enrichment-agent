"""SignalForge command-line entry point."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .cost_tracker import CostTracker, UsageRecord
from .enrichment import EnrichmentPipeline
from .llm_client import LLMClient
from .logger import configure_logging, log_event
from .search_client import TavilySearchClient
from .schemas import CompanyEnrichment, RunOutput


def build_parser() -> argparse.ArgumentParser:
    """Build the public CLI parser."""

    parser = argparse.ArgumentParser(
        prog="signalforge",
        description="Autonomous company intelligence and lead enrichment",
    )
    parser.add_argument("--domains", nargs="+", required=True, help="One or more public company domains")
    parser.add_argument("--max-pages", type=int, help="Maximum pages attempted per domain")
    parser.add_argument("--timeout", type=int, help="Page timeout in milliseconds")
    parser.add_argument("--output", default="output/output.json", help="Output JSON path")
    parser.add_argument("--no-llm", action="store_true", help="Crawl and extract public emails without LLM enrichment")
    parser.add_argument("--model", help="Override LLM_MODEL for this run")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser


def _print_progress(index: int, total: int, result: CompanyEnrichment) -> None:
    metadata = result.crawl_metadata
    print(f"[{index + 1}/{total}] {result.domain}")
    print(f"  Pages: {metadata.pages_succeeded}/{metadata.pages_attempted} successfully extracted")
    print(f"  Status: {result.processing_status}")
    print(f"  Confidence: {result.confidence_score:.3f}")


def _write_output(path_value: str, payload: RunOutput) -> Path:
    path = Path(path_value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    return path


async def execute(
    domains: list[str],
    settings: Settings,
    *,
    use_llm: bool,
    output_path: str,
) -> RunOutput:
    """Run the pipeline and persist a schema-validated JSON result."""

    started = time.perf_counter()
    logger = logging.getLogger(__name__)
    llm_client = LLMClient(settings, logger=logger) if use_llm else None
    search_client = (
        TavilySearchClient(settings.tavily_api_key)
        if settings.enable_search and settings.tavily_api_key
        else None
    )
    if settings.enable_search and search_client is None:
        log_event(
            logger,
            logging.WARNING,
            "Search enrichment disabled because TAVILY_API_KEY is not configured",
        )
    pipeline = EnrichmentPipeline(
        settings,
        llm_client=llm_client,
        search_client=search_client,
        logger=logger,
    )
    results = await pipeline.process_many(domains, use_llm=use_llm, on_complete=_print_progress)

    tracker = CostTracker(settings.llm_input_cost_per_million, settings.llm_output_cost_per_million)
    for result in results:
        usage = result.usage_metadata
        tracker.add(
            UsageRecord(
                model=usage.model,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                estimated_cost_usd=usage.estimated_cost_usd,
            )
        )
    input_tokens, output_tokens, total_tokens, estimated_cost = tracker.totals()
    payload = RunOutput(
        generated_at=datetime.now(timezone.utc),
        companies=results,
        execution_time_seconds=round(time.perf_counter() - started, 3),
        total_input_tokens=input_tokens,
        total_output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost,
        usage_available=tracker.usage_available,
    )
    _write_output(output_path, payload)
    return payload


def _print_summary(payload: RunOutput, output_path: str) -> None:
    companies = payload.companies
    successful = sum(company.processing_status == "success" for company in companies)
    partial = sum(company.processing_status == "partial" for company in companies)
    failed = sum(company.processing_status == "failed" for company in companies)
    pages_visited = sum(company.crawl_metadata.pages_attempted for company in companies)
    token_text = str(payload.total_tokens) if payload.total_tokens is not None else "unavailable"
    cost_text = f"${payload.estimated_cost_usd:.8f}" if payload.estimated_cost_usd is not None else "unavailable"
    print("\n------------------------------------------------")
    print("RUN SUMMARY")
    print("------------------------------------------------")
    print(f"Companies processed: {len(companies)}")
    print(f"Successful: {successful}")
    print(f"Partial: {partial}")
    print(f"Failed: {failed}")
    print(f"Pages visited: {pages_visited}")
    print(f"Total tokens: {token_text}")
    print(f"Estimated cost: {cost_text}")
    print(f"Execution time: {payload.execution_time_seconds:.3f} seconds")
    print(f"Results saved to {output_path}")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, validate configuration and run SignalForge."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env().with_cli_overrides(vars(args))
    except ValueError as exc:
        parser.error(str(exc))
        return 2
    configure_logging(args.verbose)
    logger = logging.getLogger(__name__)
    use_llm = not args.no_llm
    if use_llm:
        try:
            settings.validate_for_llm()
        except ValueError as exc:
            print(f"LLM configuration error: {exc}", file=sys.stderr)
            print("Use --no-llm for a crawl-only run.", file=sys.stderr)
            return 2

    print("SIGNALFORGE")
    print("Autonomous Company Intelligence\n")
    try:
        payload = asyncio.run(
            execute(args.domains, settings, use_llm=use_llm, output_path=args.output),
        )
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        log_event(logger, logging.ERROR, "Run failed", error=f"{type(exc).__name__}: {str(exc)[:400]}")
        print(f"Run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    _print_summary(payload, args.output)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
