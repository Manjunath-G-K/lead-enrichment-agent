from app.main import build_parser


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
