---
name: wenbi-bilingual-translation
description: Rewrite and translate a recording, video URL, or VTT subtitle file into Markdown that keeps the source text alongside its translation.
---

Identify the source language code and the requested target language. Call Wenbi MCP's `translate_lecture` with the input and output directory. Check `job_status` using the returned job ID and give the user the bilingual Markdown path. If the user asks to stop the run, call `cancel_job` with the job ID. If processing fails, report the log path.

For CLI use, run `wenbi speaker INPUT --source-lang SOURCE_CODE --lang TARGET -o OUTPUT_DIR`.
