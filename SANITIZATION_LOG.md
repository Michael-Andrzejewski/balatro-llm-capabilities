# Sanitization Log

This repository underwent a two-pass privacy and PII redaction audit before its finalized local commit:

1. **Pass 1 (5 parallel Gemini Helium reviewers across all transcripts, `docs/`, and `tracks/`):**
   - Redacted `21,000+` local machine home paths and bare usernames (`<USER_HOME>`, `<USER>`).
   - Redacted `349+` Google Drive file/folder IDs (`[REDACTED_DRIVE_ID]`).
   - Redacted Cloudflare tunnel URLs, hostnames, and bearer tokens (`[REDACTED_SECRET]`).
   - Redacted personal email address (`[REDACTED_EMAIL]`), private job-application note (`[REDACTED_PERSONAL]`), and local ML directory path (`<LOCAL_ML_DIR>/qwen`).
2. **Pass 2 (Full strip of borderline & non-reproduction items across 92 files, `7,903` replacements):**
   - Removed non-Balatro transcript `12` (`colab-execution-for-inkling-2-mini-base`).
   - Stripped accidental X/Twitter sidebar and trending chrome from `transcripts/23`.
   - Stripped non-reproduction interview/welfare discussion block from `transcripts/10`.
   - Redacted author name (`[AUTHOR]` / `Author-Proxy`), handle (`[AUTHOR_HANDLE]`), lab name (`[LAB_NAME]`), AI room / `.claude` local note paths (`<NOTES_DIR>`, `[REDACTED_LOCAL_NOTES]`), `tinker://` run UUIDs (`tinker://[REDACTED_RUN_ID]`), internal conversation UUIDs (`<CONV_ID>`, `<UUID>`), Google One billing/cancel URL (`[REDACTED_URL]`), `CST` timezone labels (`LOCAL_TZ`), casual personal remarks, and unrelated local apps, cached HF models, and private project names.
   - Kept all Balatro/Qwen technical code, hyperparameters, seeds, GPU/Colab compute specs, metrics, and reproducibility logs intact.
