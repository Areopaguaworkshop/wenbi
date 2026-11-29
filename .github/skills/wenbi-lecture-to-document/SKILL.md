---
name: wenbi-lecture-to-document
description: Turn a single lecture recording, video URL, or VTT subtitle file into polished Markdown in the source language.
---

Resolve the input path or URL and the destination directory. Use the source language code, such as `en` or `zh`. Call Wenbi MCP's `rewrite_lecture` and retain the returned job ID.

Check `job_status` until it reaches a terminal state. Return the rewritten Markdown path when complete. If the user asks to stop the run, call `cancel_job` with the job ID. If processing fails, report the log path. For CLI use, run `wenbi speaker INPUT --source-lang CODE --lang CODE -o OUTPUT_DIR`.
