<div align="left">
    <picture>
        <img alt="Wenbi logo" src="wenbi_logo.PNG" width="120">
    </picture>

<h1>wenbi</h1>

[![Apache-2.0 Licensed](https://img.shields.io/badge/license-Apache--2.0-brightgreen.svg?style=flat-square)](license.md)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/wenbi?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/wenbi)

</div>

Wenbi is a CLI toolkit, Python library, and local stdio MCP server that turns video, audio, URLs, and subtitle or text files into structured Markdown. It transcribes media with speaker diarization, rewrites spoken transcripts into written prose, and translates output into target languages with optional slide alignment.

## Requirements

- Python 3.11+
- `ffmpeg` on `PATH`
- An LLM provider such as Ollama running locally at `http://localhost:11434` (default model `ollama/glm-5.2:cloud`), or an API key for OpenAI, Gemini, or FreeLLMAPI

## Installation

```bash
pip install wenbi
```

Install optional extras for local ASR (`asr`), slide extraction (`slides`), slide OCR (`ocr`), DeepL translation (`deepl`), or the MCP server (`mcp`):

```bash
pip install 'wenbi[asr,slides,ocr,deepl,mcp]'
```

To install the CLI and MCP server globally with `uv`, or in editable mode from a checkout:

```bash
uv tool install 'wenbi[mcp]'
```

```bash
pip install -e '.[asr,slides,ocr,deepl,mcp]'
```

## Configuration

Wenbi reads credentials and runtime limits from environment variables:

| Variable | Purpose | Default / Fallback |
| --- | --- | --- |
| `GLADIA_API_KEY` | Cloud ASR and diarization (`--asr-provider auto`) | Falls back to local `funasr`, then `whisper` |
| `OLLAMA_API_KEY` | Ollama OpenAI-compatible `/v1` API key | `"ollama"` |
| `DEEPL_API_KEY` | DeepL translation (`--translation-engine auto`) | Falls back to LLM translation |
| `OPENAI_API_KEY` | OpenAI translation (`--translation-engine openai`) | Uses `openai/gpt-5.6-terra` (`temperature=1.0`) |
| `GOOGLE_API_KEY` | Gemini models (`gemini/...`) | `GOOGLE_API_KEY_JSON` fallback |
| `FREELLMAPI_API_KEY` | FreeLLMAPI router (`freellmapi/...`) | Uses `FREELLMAPI_BASE` (`http://127.0.0.1:3001/v1`) |
| `HUGGINGFACE_TOKEN` | Multi-language pyannote diarization (`--multi-language`) | — |

Optional variables include `DSPY_CACHEDIR` (defaults to `.dspy_cache`), `WENBI_GLADIA_COMPRESS_UPLOAD_MB` (default `50`), `WENBI_PADDLE_MODEL_DIR`, `WENBI_MCP_MAX_JOBS` (default `2`), and `WENBI_MCP_MAX_RETAINED_JOBS` (default `50`). You can also pass a YAML file with `--config` using keys such as `input`, `inputs`, `segments`, `output_dir`, `llm`, `lang`, and `chunk_length`; see [single-input.yaml](config/single-input.yaml) and [multiple-inputs.yaml](config/multiple-inputs.yaml).

## Quick start

Rewrite a video, audio file, URL, or subtitle file into Markdown:

```bash
wenbi rewrite input.mp4 --lang Chinese --llm ollama/glm-5.2:cloud
```

Inspect all subcommands and flags with `--help`:

```bash
wenbi --help
wenbi rewrite --help
```

## What it does

Wenbi runs a modular pipeline—download and audio extraction, ASR (`gladia`, `funasr`, `whisper`), optional speaker diarization, LLM rewriting, DeepL or LLM translation, and optional slide alignment (`--ppt`):

| Entry point | Stages / Behavior |
| --- | --- |
| `wenbi rewrite` (`rw`) | Download/extract → ASR → rewrite (`--style rewrite`, `academic`, or `zh-speaker`) |
| `wenbi en-en` (`enen`) | English interview ASR + diarization → rewrite with `## Questions for Clarification` → translate (Chinese default) |
| `wenbi zh-zh` (`zhzh`) | Chinese interview ASR + diarization → rewrite with `## 需要确认的问题` |
| `wenbi en-zh` (`enzh`) | Bilingual EN/ZH ASR → keep source language, drop interpreter → translate |
| `wenbi speaker` (`sp`) | Single-language multi-speaker ASR + diarization → rewrite → translate |
| `wenbi-batch` | Process all media files in a directory and optionally merge Markdown (`--md`) |
| `wenbi-mcp` | Local stdio MCP server for asynchronous lecture and batch jobs |

Appending `--ppt` (bare for base64 video frames, or `--ppt slides.pdf` for OCR + SSIM matching) aligns slides to speech timestamps on any subcommand, using `rapidfuzz` VTT matching for bilingual flows. Translation-capable subcommands (`en-en`, `en-zh`, `speaker`) apply the built-in 818-entry EN→ZH patristic glossary by default (`--no-glossary` to disable, `--glossary-file` for custom JSON). Supported inputs cover `.mp4`, `.avi`, `.mov`, `.mkv`, `.flv`, `.wmv`, `.m4v`, `.webm`, `.mp3`, `.flac`, `.aac`, `.ogg`, `.m4a`, `.opus`, `.wav`, `.vtt`, `.srt`, `.ass`, `.ssa`, `.sub`, `.smi`, `.txt`, `.md`, `.markdown`, `.docx`, and video URLs.

From Python, call `process_input`:

```python
from wenbi.main import process_input

text, md_file, csv_file, base_name = process_input(
    file_path="input.mp4",
    subcommand="rewrite",
    lang="Chinese",
    llm="ollama/glm-5.2:cloud",
)
```

## MCP and agent skills

`wenbi-mcp` exposes 5 stdio MCP tools (`rewrite_lecture`, `translate_lecture`, `process_folder`, `job_status`, `cancel_job`) alongside 3 installable agent skills for Codex, OpenCode, Pi, and Oh My Pi (OMP). See [MCP and agent skills](docs/mcp-and-agent-skills.md) for host configuration snippets, job-status behavior, and skill installation.

## Testing

Tests live under [tests/](tests) and use `pytest` (declared in the `dev` dependency group in [pyproject.toml](pyproject.toml)):

```bash
uv run pytest
```

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## Credits

Created by Ephrem Yuan ([pyproject.toml](pyproject.toml)).

## License

Licensed under Apache-2.0. See [license.md](license.md).
