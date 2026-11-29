"""Run a Wenbi CLI module and write a machine-readable job result.

The MCP server starts this module in a subprocess instead of the CLI module
directly. It captures the CLI's stdout, writes ``job_result.json`` next to the
job log, and propagates the real exit code. The manifest keeps ``job_status``
from guessing a job's outcome from human-readable text.
"""

from __future__ import annotations

import json
import re
import runpy
import sys
import traceback
from pathlib import Path
from typing import TextIO

SUCCESS_MARKER = "Speaker-aware processing completed successfully!"
REWRITTEN_RE = re.compile(r"Rewritten Markdown:\s*(.+?)\s*$")
BILINGUAL_RE = re.compile(r"Bilingual Markdown:\s*(.+?)\s*$")
SUCCESSFUL_RE = re.compile(r"^Successful:\s*(\d+)\s*$")
FAILED_RE = re.compile(r"^Failed:\s*(\d+)\s*$")
ERROR_RE = re.compile(r"\bError(?: processing .*?)?:\s*(.+?)\s*$")


class ResultScanner:
    """Scan CLI output line by line and remember the fields Wenbi prints."""

    def __init__(self) -> None:
        self._buffer = ""
        self.success_marker = False
        self.rewritten_md: str | None = None
        self.bilingual_md: str | None = None
        self.successful: int | None = None
        self.failed: int | None = None
        self.error: str | None = None

    def feed(self, text: str) -> None:
        self._buffer += text
        *lines, self._buffer = self._buffer.split("\n")
        for line in lines:
            self._line(line)

    def close(self) -> None:
        if self._buffer:
            self._line(self._buffer)
            self._buffer = ""

    def _line(self, line: str) -> None:
        line = line.rstrip("\r")
        if SUCCESS_MARKER in line:
            self.success_marker = True
        match = REWRITTEN_RE.search(line)
        if match:
            self.rewritten_md = match.group(1).strip()
        match = BILINGUAL_RE.search(line)
        if match:
            self.bilingual_md = match.group(1).strip()
        match = SUCCESSFUL_RE.match(line)
        if match:
            self.successful = int(match.group(1))
        match = FAILED_RE.match(line)
        if match:
            self.failed = int(match.group(1))
        match = ERROR_RE.search(line)
        if match:
            self.error = match.group(1).strip()


class Tee:
    """Write to the real stream while feeding a scanner."""

    def __init__(self, stream: TextIO, scanner: ResultScanner) -> None:
        self._stream = stream
        self._scanner = scanner
        self.encoding = getattr(stream, "encoding", "utf-8")
        self.errors = getattr(stream, "errors", "replace")

    def write(self, text: str) -> int:
        self._scanner.feed(text)
        return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()

    def fileno(self) -> int:
        return self._stream.fileno()

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def decide(workflow: str, exit_code: int, scanner: ResultScanner) -> dict:
    """Translate the captured fields into a job result."""
    payload: dict = {
        "status": "failed",
        "exit_code": exit_code,
        "successful": scanner.successful,
        "failed": scanner.failed,
        "rewritten_md": scanner.rewritten_md,
        "bilingual_md": scanner.bilingual_md,
        "error": None,
    }
    if exit_code != 0:
        if scanner.error:
            payload["error"] = scanner.error
        return payload

    if workflow == "batch":
        if scanner.successful is None or scanner.failed is None:
            return payload
        if scanner.successful == 0 and scanner.failed == 0:
            payload["status"] = "completed"
        elif scanner.successful == 0:
            payload["status"] = "failed"
        elif scanner.failed:
            payload["status"] = "partial"
        else:
            payload["status"] = "completed"
        if payload["status"] == "failed" and scanner.error:
            payload["error"] = scanner.error
        return payload

    if not scanner.success_marker:
        if scanner.error:
            payload["error"] = scanner.error
        return payload
    if workflow == "translate":
        if scanner.bilingual_md:
            payload["status"] = "completed"
    elif scanner.rewritten_md:
        payload["status"] = "completed"
    if payload["status"] == "failed" and scanner.error:
        payload["error"] = scanner.error
    return payload


def _write_manifest(path: Path, payload: dict) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def main() -> int:
    if len(sys.argv) < 4:
        print(
            "Usage: python -m wenbi.job_runner WORKFLOW RESULT_PATH MODULE [ARGS...]",
            file=sys.stderr,
        )
        return 2

    workflow, result_path, module, *module_args = sys.argv[1:]
    scanner = ResultScanner()
    original_stdout, original_stderr = sys.stdout, sys.stderr
    stdout = Tee(original_stdout, scanner)
    stderr = Tee(original_stderr, scanner)
    sys.stdout = stdout
    sys.stderr = stderr
    exit_code = 0

    try:
        sys.argv = [module, *module_args]
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    except SystemExit as exc:
        if exc.code is None:
            exit_code = 0
        elif isinstance(exc.code, int):
            exit_code = exc.code
        else:
            print(exc.code, file=sys.stderr)
            exit_code = 1
    except BaseException as exc:  # noqa: BLE001 - the manifest must record any failure
        exit_code = 1
        traceback.print_exc()
        if scanner.error is None:
            scanner.error = f"{type(exc).__name__}: {exc}"
    finally:
        scanner.close()
        try:
            stdout.flush()
            stderr.flush()
        except OSError:
            pass
        payload = decide(workflow, exit_code, scanner)
        try:
            _write_manifest(Path(result_path), payload)
        except OSError:
            traceback.print_exc()
        sys.stdout = original_stdout
        sys.stderr = original_stderr

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
