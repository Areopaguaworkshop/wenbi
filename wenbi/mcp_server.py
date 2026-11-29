"""Local stdio server for Wenbi processing jobs."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer("Wenbi")


def _env_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, str(default))))
    except ValueError:
        return default


MAX_RUNNING_JOBS = _env_int("WENBI_MCP_MAX_JOBS", 2)
MAX_RETAINED_JOBS = _env_int("WENBI_MCP_MAX_RETAINED_JOBS", 50)
LOG_READ_BYTES = 2_000_000


@dataclass
class Job:
    process: subprocess.Popen
    folder: Path
    workflow: str
    cancelled: bool = False


jobs: dict[str, Job] = {}


def _running_jobs() -> int:
    return sum(job.process.poll() is None for job in jobs.values())


def _prune_jobs() -> None:
    """Drop the oldest completed jobs so the registry cannot grow forever."""
    excess = len(jobs) - MAX_RETAINED_JOBS
    if excess <= 0:
        return
    for job_id, job in list(jobs.items()):
        if excess <= 0:
            break
        if job.process.poll() is not None:
            del jobs[job_id]
            excess -= 1


def _terminate(job: Job) -> None:
    """Stop a job and its child processes, then wait for it to exit."""
    process = job.process
    if process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            process.terminate()
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                process.kill()
        else:
            process.kill()
        process.wait(timeout=5)


def _start(module: str, args: list[str], output_dir: str, workflow: str) -> dict:
    if not output_dir.strip():
        raise ToolError("output_dir is required")
    _prune_jobs()
    if _running_jobs() >= MAX_RUNNING_JOBS:
        raise ToolError(
            f"Too many Wenbi jobs are already running (limit {MAX_RUNNING_JOBS}). "
            "Wait for one to finish or cancel it with cancel_job."
        )

    try:
        root = Path(output_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        folder = Path(mkdtemp(prefix="wenbi-", dir=root))
    except OSError as exc:
        raise ToolError(f"Cannot create the output directory under {output_dir!r}: {exc}") from exc

    result_path = folder / "job_result.json"
    # -P keeps the host's working directory off sys.path, so a local wenbi/
    # checkout cannot shadow the installed package used by the job worker.
    command = [
        sys.executable,
        "-P",
        "-u",
        "-m",
        "wenbi.job_runner",
        workflow,
        str(result_path),
        module,
        *args,
        "--output-dir",
        str(folder),
    ]
    popen_kwargs: dict = {}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    try:
        with (folder / "job.log").open("wb") as log:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                **popen_kwargs,
            )
    except OSError as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise ToolError(f"Failed to start the Wenbi job: {exc}") from exc

    jobs[folder.name] = Job(process=process, folder=folder, workflow=workflow)
    return {"job_id": folder.name, "status": "running", "output_dir": str(folder)}


def _lecture_input(source: str) -> str:
    if source.startswith(("https://", "http://", "www.")):
        return source
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise ToolError(f"Input file does not exist: {path}")
    return str(path)


def _require_language(value: str, name: str) -> str:
    value = value.strip()
    if not value:
        raise ToolError(f"{name} is required, for example en or zh")
    return value


_LANGUAGE_ALIASES = {
    "en": "en",
    "eng": "en",
    "english": "en",
    "zh": "zh",
    "zho": "zh",
    "chi": "zh",
    "chinese": "zh",
    "mandarin": "zh",
}


def _language_key(value: str) -> str:
    value = value.strip().lower()
    return _LANGUAGE_ALIASES.get(value, value)


def _read_log(log: Path) -> str:
    try:
        size = log.stat().st_size
        with log.open("rb") as stream:
            if size > LOG_READ_BYTES:
                stream.seek(size - LOG_READ_BYTES)
            return stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _status_from_log(workflow: str, exit_code: int, text: str) -> dict:
    """Fallback parser for older jobs or a runner that failed before writing its result."""
    result: dict = {"exit_code": exit_code}
    if exit_code != 0:
        result["status"] = "failed"
        return result

    if workflow == "batch":
        counts = re.findall(r"Successful:\s*(\d+)\s+Failed:\s*(\d+)", text)
        if not counts:
            successful = re.findall(r"^Successful:\s*(\d+)\s*$", text, re.MULTILINE)
            failed = re.findall(r"^Failed:\s*(\d+)\s*$", text, re.MULTILINE)
            if successful and failed:
                counts = [(successful[-1], failed[-1])]
        if not counts:
            result["status"] = "failed"
            return result
        successful_count, failed_count = map(int, counts[-1])
        result.update(successful=successful_count, failed=failed_count)
        if successful_count == 0 and failed_count == 0:
            result["status"] = "completed"
        elif successful_count == 0:
            result["status"] = "failed"
        elif failed_count:
            result["status"] = "partial"
        else:
            result["status"] = "completed"
        return result

    if "Speaker-aware processing completed successfully!" not in text:
        result["status"] = "failed"
        return result

    rewritten = re.findall(r"Rewritten Markdown:\s*(.+)", text)
    bilingual = re.findall(r"Bilingual Markdown:\s*(.+)", text)
    if rewritten:
        result["rewritten_md"] = rewritten[-1].strip()
    if bilingual:
        result["bilingual_md"] = bilingual[-1].strip()
    if workflow == "translate":
        result["status"] = "completed" if bilingual else "failed"
    else:
        result["status"] = "completed" if rewritten else "failed"
    return result


@server.tool()
def rewrite_lecture(source: str, source_language: str, output_dir: str) -> dict:
    """Start a same-language lecture rewrite from local media, VTT, or an HTTP(S) URL. Use a language code such as en or zh."""
    language = _require_language(source_language, "source_language")
    return _start(
        "wenbi.cli",
        ["speaker", _lecture_input(source), "--source-lang", language, "--lang", language],
        output_dir,
        "rewrite",
    )


@server.tool()
def translate_lecture(
    source: str, source_language: str, target_language: str, output_dir: str
) -> dict:
    """Start a lecture rewrite and translation from media, VTT, or a URL. Produces bilingual Markdown."""
    source_language = _require_language(source_language, "source_language")
    target_language = _require_language(target_language, "target_language")
    if _language_key(source_language) == _language_key(target_language):
        raise ToolError(
            "source_language and target_language are the same; "
            "use rewrite_lecture for same-language output"
        )
    return _start(
        "wenbi.cli",
        [
            "speaker",
            _lecture_input(source),
            "--source-lang",
            source_language,
            "--lang",
            target_language,
        ],
        output_dir,
        "translate",
    )


@server.tool()
def process_folder(input_dir: str, target_language: str, output_dir: str) -> dict:
    """Start a batch rewrite of the media files directly in a local folder."""
    target_language = _require_language(target_language, "target_language")
    if not input_dir.strip():
        raise ToolError("input_dir is required")
    folder = Path(input_dir).expanduser().resolve()
    if not folder.is_dir():
        raise ToolError(f"Input directory does not exist: {folder}")
    return _start("wenbi.batch", [str(folder), "--lang", target_language], output_dir, "batch")


@server.tool()
def job_status(job_id: str) -> dict:
    """Check a job started by this server. Reports status, exit code, result paths, and output files once it exits."""
    job = jobs.get(job_id)
    if job is None:
        raise ToolError(f"Unknown job ID: {job_id}")

    folder = job.folder
    log = folder / "job.log"
    manifest = folder / "job_result.json"
    result: dict = {
        "job_id": job_id,
        "log_path": str(log),
        "output_dir": str(folder),
    }
    exit_code = job.process.poll()
    if exit_code is None:
        return {**result, "status": "running"}

    if job.cancelled:
        result.update(status="cancelled", exit_code=exit_code)
    else:
        data = None
        if manifest.is_file():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = None
        if data is not None:
            result.update(
                status=data.get("status", "failed"),
                exit_code=data.get("exit_code", exit_code),
            )
            for key in ("successful", "failed", "rewritten_md", "bilingual_md", "error"):
                if data.get(key) is not None:
                    result[key] = data[key]
        else:
            result.update(_status_from_log(job.workflow, exit_code, _read_log(log)))

    result["files"] = sorted(
        str(path)
        for path in folder.rglob("*")
        if path.is_file() and path not in {log, manifest}
    )
    return result


@server.tool()
def cancel_job(job_id: str) -> dict:
    """Stop a running job and keep any files it has already produced."""
    job = jobs.get(job_id)
    if job is None:
        raise ToolError(f"Unknown job ID: {job_id}")
    if job.process.poll() is not None:
        return {
            "job_id": job_id,
            "status": "not_running",
            "exit_code": job.process.returncode,
            "log_path": str(job.folder / "job.log"),
            "output_dir": str(job.folder),
        }

    job.cancelled = True
    _terminate(job)
    return {
        "job_id": job_id,
        "status": "cancelled",
        "exit_code": job.process.returncode,
        "log_path": str(job.folder / "job.log"),
        "output_dir": str(job.folder),
    }


def main() -> None:
    try:
        server.run()
    finally:
        for job in jobs.values():
            _terminate(job)


if __name__ == "__main__":
    main()
