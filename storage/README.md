# storage/

Local data that never goes into git: model weights, reference voices, generated audio.

- `models/original/` - the untouched Habibi-TTS ALG checkpoint, downloaded at a pinned
  revision by the adapter. Never overwrite it; fine-tuned checkpoints get their own folder.
- `baseline/` - outputs of `training/scripts/run_baseline.py`, one folder per model version.

In production this directory is replaced by S3-compatible object storage.
