from datetime import UTC, datetime

from app.config import Settings
from app.main import _write_output, build_parser
from app.schemas import RunOutput


def test_cli_accepts_arbitrary_domains_and_runtime_overrides() -> None:
    args = build_parser().parse_args(
        [
            "--domains",
            "postman.com",
            "custom.example.org",
            "--max-pages",
            "4",
            "--timeout",
            "15000",
            "--no-llm",
            "--output",
            "output/test.json",
        ]
    )
    assert args.domains == ["postman.com", "custom.example.org"]
    assert args.max_pages == 4
    assert args.timeout == 15000
    assert args.no_llm is True


def test_default_settings_load_without_env_file(monkeypatch) -> None:
    monkeypatch.setattr("app.config.load_dotenv", lambda: None)
    for name in ("LLM_MODEL", "LLM_BASE_URL", "USER_AGENT"):
        monkeypatch.delenv(name, raising=False)
    config = Settings.from_env()
    defaults = Settings()
    assert (config.llm_model, config.llm_base_url, config.user_agent) == (
        defaults.llm_model,
        defaults.llm_base_url,
        defaults.user_agent,
    )


def test_export_uses_portable_line_endings(tmp_path) -> None:
    payload = RunOutput(generated_at=datetime.now(UTC), companies=[], execution_time_seconds=0)
    path = _write_output(str(tmp_path / "output.json"), payload)
    raw = path.read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw
    assert RunOutput.model_validate_json(raw) == payload


def test_settings_repr_omits_provider_keys() -> None:
    settings = Settings(groq_api_key="groq-test-value", tavily_api_key="tavily-test-value")
    assert "groq-test-value" not in repr(settings)
    assert "tavily-test-value" not in repr(settings)
