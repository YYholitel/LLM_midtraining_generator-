# Auto-Sync to GitHub on Every Update

Whenever code, configuration, or documentation in this repository is updated:

1. **Always commit and push** the changes to `origin/main` (`https://github.com/YYholitel/Meta-scaling-verifier-`).
2. **Use `scripts/git_sync.py`** so every commit automatically gets:
   - A Beijing time prefix in the commit subject: `[YYYY-MM-DD HH:MM:SS +08:00] <本次改动说明>`
   - A corresponding timestamped entry appended to `CHANGELOG.md` explaining what the commit did and which files changed
   - A large-file safety check (> 50 MB blocked so model weights in `models/**/*.safetensors` are never pushed)
3. **Review and stage only the files for this update, then run**:
   ```bash
   python scripts/git_sync.py "简洁说明本次提交做了什么" --details "具体改动和验证结果"
   ```
   Optionally include `--details "..."` for multi-line details.
4. Report the commit hash, timestamp, and push status to the user after pushing.

Publish data assets and data manifests to the separate [data repository](https://github.com/YYholitel/LLM_midtraining_generator-) using the data release procedure in `AGENTS.md`.
