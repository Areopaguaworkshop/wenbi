# Changelog

## 0.144.1

- Run MCP job workers with Python's `-P` flag so a local `wenbi/` directory cannot shadow the installed package. Editable and checkout installs still resolve through site-packages.

## 0.144.0

- Run MCP jobs through a result writer that stores `job_result.json` next to `job.log`. `job_status` now reports `completed`, `partial`, `failed`, or `cancelled` from that manifest instead of guessing from log text, and returns `rewritten_md` / `bilingual_md` paths when available.
- Raise MCP `ToolError` for missing inputs, bad language arguments, unknown job IDs, and process-start failures so the caller receives the actual error message.
- Add `cancel_job`, cap concurrent jobs with `WENBI_MCP_MAX_JOBS` (default 2), and prune old completed jobs.
- Add MCP server and job-runner tests.
- Document and script native MCP and skill setup for Codex, OpenCode, Pi, and Oh My Pi (OMP).
- Update `uv.lock` and allow `CHANGELOG.md` and skill files through `.gitignore`.

## 0.143.0

- Add a local stdio MCP server with the optional `wenbi[mcp]` dependency and the `wenbi-mcp` command.
- Expose lecture rewriting, bilingual translation, and folder processing through MCP. Long-running jobs return a job ID and write results and logs to a dedicated output directory.
- Add three agent skills for these workflows and document how to connect an MCP host.
