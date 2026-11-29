---
name: wenbi-batch-processing
description: Process the recordings directly inside a local folder with shared Wenbi language settings.
---

Identify the local input directory, destination directory, and target language. Call Wenbi MCP's `process_folder`, then track the job with `job_status`. Report the output directory and successful and failed counts when available. If the user asks to stop the run, call `cancel_job` with the job ID. If some files failed, give the user the log path and preserve the successful outputs.

For CLI use, run `wenbi-batch INPUT_DIR --lang TARGET --output-dir OUTPUT_DIR`.
