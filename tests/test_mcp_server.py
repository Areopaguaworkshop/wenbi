import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("mcp")

from mcp.server.mcpserver.exceptions import ToolError

from wenbi import mcp_server


class FakeProcess:
    def __init__(self, returncode=None):
        self.returncode = returncode

    def poll(self):
        return self.returncode


@pytest.fixture(autouse=True)
def clear_jobs():
    mcp_server.jobs.clear()
    yield
    mcp_server.jobs.clear()


def make_job(tmp_path, returncode=0, workflow="rewrite", cancelled=False):
    folder = tmp_path / "job"
    folder.mkdir(exist_ok=True)
    (folder / "job.log").write_text("", encoding="utf-8")
    job = mcp_server.Job(
        process=FakeProcess(returncode),
        folder=folder,
        workflow=workflow,
        cancelled=cancelled,
    )
    mcp_server.jobs["job-1"] = job
    return job, folder


def test_job_status_reads_manifest(tmp_path):
    _, folder = make_job(tmp_path)
    (folder / "job_result.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "exit_code": 0,
                "successful": None,
                "failed": None,
                "rewritten_md": "/tmp/out/lecture_rewritten.md",
                "bilingual_md": None,
                "error": None,
            }
        ),
        encoding="utf-8",
    )
    (folder / "lecture_rewritten.md").write_text("body", encoding="utf-8")

    result = mcp_server.job_status("job-1")

    assert result["status"] == "completed"
    assert result["rewritten_md"] == "/tmp/out/lecture_rewritten.md"
    assert "bilingual_md" not in result
    assert str(folder / "lecture_rewritten.md") in result["files"]
    assert str(folder / "job_result.json") not in result["files"]


def test_job_status_falls_back_to_log(tmp_path):
    _, folder = make_job(tmp_path)
    (folder / "job.log").write_text(
        "Speaker-aware processing completed successfully!\n"
        "Rewritten Markdown: /tmp/out/lecture_rewritten.md\n"
        "Bilingual Markdown: /tmp/out/lecture_en_zh.md\n",
        encoding="utf-8",
    )

    result = mcp_server.job_status("job-1")

    assert result["status"] == "completed"
    assert result["rewritten_md"] == "/tmp/out/lecture_rewritten.md"
    assert result["bilingual_md"] == "/tmp/out/lecture_en_zh.md"


def test_batch_empty_folder_is_completed(tmp_path):
    _, folder = make_job(tmp_path, workflow="batch")
    (folder / "job.log").write_text("Successful: 0\nFailed: 0\n", encoding="utf-8")

    result = mcp_server.job_status("job-1")

    assert result["status"] == "completed"
    assert result["successful"] == 0
    assert result["failed"] == 0


def test_cancelled_status(tmp_path):
    make_job(tmp_path, returncode=-15, workflow="translate", cancelled=True)

    result = mcp_server.job_status("job-1")

    assert result["status"] == "cancelled"
    assert result["exit_code"] == -15


def test_unknown_job_raises_tool_error():
    with pytest.raises(ToolError, match="Unknown job ID"):
        mcp_server.job_status("missing")


def test_missing_source_raises_tool_error(tmp_path):
    with pytest.raises(ToolError, match="Input file does not exist"):
        mcp_server.rewrite_lecture(
            str(tmp_path / "missing.vtt"), "en", str(tmp_path / "out")
        )


def test_same_translation_language_is_rejected(tmp_path):
    with pytest.raises(ToolError, match="same"):
        mcp_server.translate_lecture(
            str(tmp_path / "missing.vtt"), "en", "en", str(tmp_path / "out")
        )


def test_same_language_alias_is_rejected(tmp_path):
    with pytest.raises(ToolError, match="same"):
        mcp_server.translate_lecture(
            str(tmp_path / "missing.vtt"), "zh", "Chinese", str(tmp_path / "out")
        )


def test_empty_output_dir_is_rejected(tmp_path):
    source = tmp_path / "lecture.vtt"
    source.write_text("", encoding="utf-8")
    with pytest.raises(ToolError, match="output_dir is required"):
        mcp_server.rewrite_lecture(str(source), "en", "")


def test_empty_input_dir_is_rejected():
    with pytest.raises(ToolError, match="input_dir is required"):
        mcp_server.process_folder("", "Chinese", "/tmp/out")


def test_empty_language_is_rejected(tmp_path):
    with pytest.raises(ToolError, match="source_language is required"):
        mcp_server.rewrite_lecture(
            str(tmp_path / "missing.vtt"), "  ", str(tmp_path / "out")
        )


def test_job_limit_is_enforced(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_server, "MAX_RUNNING_JOBS", 1)
    make_job(tmp_path, returncode=None)
    source = tmp_path / "lecture.vtt"
    source.write_text("", encoding="utf-8")

    with pytest.raises(ToolError, match="Too many Wenbi jobs"):
        mcp_server.rewrite_lecture(str(source), "en", str(tmp_path / "out"))


def test_completed_jobs_are_pruned(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_server, "MAX_RETAINED_JOBS", 2)
    for index in range(3):
        folder = tmp_path / f"job-{index}"
        folder.mkdir()
        mcp_server.jobs[f"job-{index}"] = mcp_server.Job(
            process=FakeProcess(0), folder=folder, workflow="rewrite"
        )

    mcp_server._prune_jobs()

    assert list(mcp_server.jobs) == ["job-1", "job-2"]


def test_start_uses_job_runner(tmp_path, monkeypatch):
    captured = {}

    def fake_popen(command, **kwargs):
        captured["command"] = command
        return FakeProcess(None)

    monkeypatch.setattr(mcp_server.subprocess, "Popen", fake_popen)

    mcp_server._start("wenbi.cli", ["speaker", "input.vtt"], str(tmp_path), "rewrite")

    command = captured["command"]
    assert command[:5] == [sys.executable, "-P", "-u", "-m", "wenbi.job_runner"]
    assert command[5] == "rewrite"
    assert command[6].endswith("job_result.json")
    assert command[7] == "wenbi.cli"
    assert command[-2] == "--output-dir"
    assert command[-1].startswith(str(tmp_path))


def test_cancel_finished_job(tmp_path):
    make_job(tmp_path, returncode=0)

    result = mcp_server.cancel_job("job-1")

    assert result["status"] == "not_running"


def test_cancel_running_job(tmp_path):
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=(os.name == "posix"),
    )
    folder = tmp_path / "job"
    folder.mkdir()
    (folder / "job.log").write_text("", encoding="utf-8")
    mcp_server.jobs["job-1"] = mcp_server.Job(
        process=process, folder=folder, workflow="rewrite"
    )

    try:
        result = mcp_server.cancel_job("job-1")
        assert result["status"] == "cancelled"
        assert process.poll() is not None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
