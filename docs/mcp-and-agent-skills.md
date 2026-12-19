# MCP and agent skills

Wenbi ships a local stdio MCP server (`wenbi-mcp`) and three agent skills so Codex, OpenCode, Pi, and Oh My Pi (OMP) can run lecture rewrites, bilingual translations, and batch folder jobs.

Install the CLI and MCP server for your user:

```bash
uv tool install 'wenbi[mcp]'
uv tool update-shell
command -v wenbi-mcp
```

Use the absolute path printed by `command -v wenbi-mcp` in the host configurations below, or run from a local checkout with:

```bash
uv --directory /path/to/wenbi run --extra mcp wenbi-mcp
```

Each host starts `wenbi-mcp` over stdio and uses the same provider environment variables (`GLADIA_API_KEY`, `DEEPL_API_KEY`, `OPENAI_API_KEY`, `OLLAMA_API_KEY`) and system tools (`ffmpeg`) as the CLI.

## Host setup and MCP tools

### Codex

```bash
codex mcp add wenbi -- "$(command -v wenbi-mcp)"
codex mcp list
```

Or add this entry to `~/.codex/config.toml`:

```toml
[mcp_servers.wenbi]
command = "/absolute/path/to/wenbi-mcp"
args = []
```

### OpenCode

Merge this into `~/.config/opencode/opencode.json`, keeping existing entries:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "wenbi": {
        "type": "local",
        "command": ["/absolute/path/to/wenbi-mcp"]
      }
    }
  }
}
```

Then verify with `opencode mcp list`.

### Pi

```bash
pi mcp add wenbi -- "$(command -v wenbi-mcp)"
pi mcp list
```

If your session uses `pi-mcp-adapter`, inspect the server from `/mcp`.

### Oh My Pi (OMP)

Merge this into `~/.omp/agent/mcp.json` (or the active profile directory):

```json
{
  "mcpServers": {
    "wenbi": {
      "command": "/absolute/path/to/wenbi-mcp",
      "args": []
    }
  }
}
```

### Available MCP tools

| Tool | Parameters | Purpose |
| --- | --- | --- |
| `rewrite_lecture` | `source`, `source_language`, `output_dir` | Same-language rewrite from media, VTT, or URL |
| `translate_lecture` | `source`, `source_language`, `target_language`, `output_dir` | Rewrite and translate to bilingual Markdown |
| `process_folder` | `input_dir`, `target_language`, `output_dir` | Batch rewrite of media files directly in a folder |
| `job_status` | `job_id` | Poll status (`running`, `completed`, `partial`, `failed`, `cancelled`) and output paths |
| `cancel_job` | `job_id` | Terminate a running job while keeping existing files |

Each run creates a `wenbi-*` subdirectory under `output_dir` containing `job.log`, `job_result.json`, and generated outputs. Job IDs live in the running server process memory, so keep the MCP connection open while jobs run. Concurrency defaults to 2 running jobs (`WENBI_MCP_MAX_JOBS`) and 50 retained completed entries (`WENBI_MCP_MAX_RETAINED_JOBS`).

## Agent skills

Run [install_skills.sh](../scripts/install_skills.sh) from a checkout to copy the three skills into `~/.agents/skills`, `${XDG_CONFIG_HOME:-$HOME/.config}/opencode/skills`, and `~/.omp/agent/skills`:

```bash
./scripts/install_skills.sh
```

The skills live under [`.github/skills/`](../.github/skills):

- [`wenbi-lecture-to-document`](../.github/skills/wenbi-lecture-to-document/SKILL.md) — turn a single recording, video URL, or VTT file into polished Markdown in the source language.
- [`wenbi-bilingual-translation`](../.github/skills/wenbi-bilingual-translation/SKILL.md) — rewrite and translate a recording, video URL, or VTT file into side-by-side bilingual Markdown.
- [`wenbi-batch-processing`](../.github/skills/wenbi-batch-processing/SKILL.md) — batch-process recordings inside a local folder with shared language settings.
