import json
import sys

import pytest

from wenbi import job_runner


def _scan(*lines: str) -> job_runner.ResultScanner:
    scanner = job_runner.ResultScanner()
    for line in lines:
        scanner.feed(f"{line}\n")
    scanner.close()
    return scanner


def test_scanner_reads_paths_across_writes():
    scanner = job_runner.ResultScanner()
    scanner.feed("Speaker-aware processing completed successfully!\n")
    scanner.feed("Rewritten Markdown: /tmp/out/lecture_rewritten.md\n")
    scanner.feed("Bilingual Markdown: /tmp/out/lecture_en_zh.md\n")
    scanner.close()

    result = job_runner.decide("translate", 0, scanner)
    assert result["status"] == "completed"
    assert result["rewritten_md"] == "/tmp/out/lecture_rewritten.md"
    assert result["bilingual_md"] == "/tmp/out/lecture_en_zh.md"


def test_scanner_handles_split_lines():
    scanner = job_runner.ResultScanner()
    scanner.feed("Speaker-aware processing completed success")
    scanner.feed("fully!\nRewritten Markdown: /tmp/out/a.md\n")
    scanner.close()

    assert scanner.success_marker is True
    assert scanner.rewritten_md == "/tmp/out/a.md"


@pytest.mark.parametrize(
    ("successful", "failed", "expected"),
    [
        (0, 0, "completed"),
        (0, 3, "failed"),
        (2, 1, "partial"),
        (3, 0, "completed"),
    ],
)
def test_batch_status(successful, failed, expected):
    scanner = _scan(f"Successful: {successful}", f"Failed: {failed}")
    assert job_runner.decide("batch", 0, scanner)["status"] == expected


def test_translate_requires_bilingual_output():
    scanner = _scan(
        "Speaker-aware processing completed successfully!",
        "Rewritten Markdown: /tmp/out/lecture_rewritten.md",
    )
    assert job_runner.decide("translate", 0, scanner)["status"] == "failed"


def test_nonzero_exit_is_failed():
    scanner = _scan("Successful: 1", "Failed: 0")
    assert job_runner.decide("batch", 1, scanner)["status"] == "failed"


def test_main_writes_manifest(tmp_path, monkeypatch):
    module = tmp_path / "stub_job.py"
    module.write_text(
        "print('Speaker-aware processing completed successfully!')\n"
        "print('Rewritten Markdown: /tmp/out/stub_rewritten.md')\n",
        encoding="utf-8",
    )
    result_path = tmp_path / "job_result.json"
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(
        sys,
        "argv",
        ["wenbi.job_runner", "rewrite", str(result_path), "stub_job"],
    )

    assert job_runner.main() == 0

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    assert payload["rewritten_md"] == "/tmp/out/stub_rewritten.md"


def test_main_records_failure(tmp_path, monkeypatch):
    module = tmp_path / "stub_failure.py"
    module.write_text(
        "import sys\nprint('Error: no provider configured')\nsys.exit(3)\n",
        encoding="utf-8",
    )
    result_path = tmp_path / "job_result.json"
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(
        sys,
        "argv",
        ["wenbi.job_runner", "rewrite", str(result_path), "stub_failure"],
    )

    assert job_runner.main() == 3

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["exit_code"] == 3
