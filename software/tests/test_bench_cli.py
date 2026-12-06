from kiku_core.bench_cli import run_benchmark


def test_bench_cli_passes_all_traps_and_meets_latency_budget():
    report = run_benchmark()
    assert report.total_cases >= 8
    assert report.kiku_passed == report.total_cases
    assert report.naive_rag_passed < report.kiku_passed
    assert report.p95_ms < 150.0
    text = report.format_terminal()
    assert "Наивный RAG" in text
    assert "Кику" in text
    assert "p95" in text
