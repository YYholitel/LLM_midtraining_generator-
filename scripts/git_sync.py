"""Stage, record timestamped entry in CHANGELOG.md, commit, and push to GitHub."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHANGELOG_PATH = PROJECT_ROOT / "CHANGELOG.md"
MAX_FILE_SIZE_MB = 50
SHANGHAI_TIMEZONE = timezone(timedelta(hours=8))
TARGET_URL = "https://github.com/YYholitel/LLM_midtraining_generator-"


def run_git(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=check,
    )


def get_timestamp() -> str:
    return datetime.now(SHANGHAI_TIMEZONE).isoformat(sep=" ", timespec="seconds")


def get_changed_files() -> list[tuple[str, str]]:
    fields = run_git(["diff", "--cached", "--name-status", "--no-renames", "-z"]).stdout.split("\0")
    return list(zip(fields[0:-1:2], fields[1:-1:2], strict=True))


def check_large_files(changed: list[tuple[str, str]]) -> None:
    oversized: list[tuple[str, float]] = []
    for status, rel_path in changed:
        if "D" in status:
            continue
        size = int(run_git(["cat-file", "-s", f":{rel_path}"]).stdout)
        size_mb = size / (1024 * 1024)
        if size_mb > MAX_FILE_SIZE_MB:
            oversized.append((rel_path, size_mb))
    if oversized:
        lines = [f"  - {p} ({mb:.1f} MB)" for p, mb in oversized]
        raise SystemExit(
            f"[ERROR] Refusing to commit files larger than {MAX_FILE_SIZE_MB} MB:\n"
            + "\n".join(lines)
            + "\nPlease add them to .gitignore first."
        )


def update_changelog(
    timestamp: str,
    summary: str,
    details: str | None,
    changed: list[tuple[str, str]],
) -> None:
    header = (
        "# Commit Changelog\n\n"
        "每次更新自动记录提交时间戳、本次改动内容与涉及文件。\n\n"
    )
    if CHANGELOG_PATH.exists():
        existing = CHANGELOG_PATH.read_text(encoding="utf-8")
    else:
        existing = header

    if not existing.startswith("# Commit Changelog"):
        existing = header + existing

    file_lines = [
        f"  - `{status}` `{path}`"
        for status, path in changed
        if path != "CHANGELOG.md"
    ]
    entry_lines = [f"## [{timestamp}] {summary}"]
    if details:
        entry_lines.append("")
        entry_lines.append(details.strip())
    if file_lines:
        entry_lines.append("")
        entry_lines.append("- **Changed files:**")
        entry_lines.extend(file_lines)
    entry_block = "\n".join(entry_lines) + "\n\n"

    marker = "\n\n"
    first_break = existing.find(marker)
    second_break = existing.find(marker, first_break + len(marker)) if first_break != -1 else -1
    if second_break != -1:
        insert_pos = second_break + len(marker)
        updated = existing[:insert_pos] + entry_block + existing[insert_pos:]
    else:
        updated = existing.rstrip() + "\n\n" + entry_block

    CHANGELOG_PATH.write_text(updated.rstrip() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Commit with timestamp + changelog entry and push to GitHub."
    )
    parser.add_argument(
        "summary",
        help="Short description of what this update did.",
    )
    parser.add_argument(
        "--details",
        default=None,
        help="Optional multi-line details for the commit body and CHANGELOG.md.",
    )
    parser.add_argument(
        "--branch",
        default="main",
        help="Target remote branch (default: main).",
    )
    parser.add_argument(
        "--no-push",
        action="store_true",
        help="Create the timestamped commit locally without pushing.",
    )
    args = parser.parse_args()

    changed = get_changed_files()
    if not changed:
        parser.error("No staged changes. Review and stage the files for this update first.")
    if run_git(["diff", "--quiet", "--", "CHANGELOG.md"], check=False).returncode != 0:
        parser.error("Review or stage the existing CHANGELOG.md edits first.")
    run_git(["diff", "--cached", "--check"])

    check_large_files(changed)
    target_ref = f"refs/heads/{args.branch}"
    if not args.no_push:
        urls = run_git(["remote", "get-url", "--push", "--all", "origin"]).stdout.splitlines()
        if [url.removesuffix(".git") for url in urls] != [TARGET_URL]:
            parser.error(f"origin push URL must be {TARGET_URL}")
        run_git(["check-ref-format", target_ref])

    timestamp = get_timestamp()
    update_changelog(timestamp, args.summary, args.details, changed)

    run_git(["add", "--", "CHANGELOG.md"])
    run_git(["diff", "--cached", "--check"])

    commit_title = f"[{timestamp}] {args.summary}"
    commit_cmd = ["commit", "-m", commit_title]
    if args.details:
        commit_cmd.extend(["-m", args.details.strip()])

    commit_res = run_git(commit_cmd, check=False)
    if commit_res.returncode != 0:
        print(commit_res.stdout)
        print(commit_res.stderr, file=sys.stderr)
        raise SystemExit(commit_res.returncode)
    print(commit_res.stdout.strip())

    if not args.no_push:
        pushed_sha = run_git(["rev-parse", "HEAD"]).stdout.strip()
        push_res = run_git(["push", "origin", f"{pushed_sha}:{target_ref}"], check=False)
        if push_res.returncode != 0:
            print(push_res.stdout)
            print(push_res.stderr, file=sys.stderr)
            raise SystemExit(push_res.returncode)
        print(push_res.stdout.strip() or push_res.stderr.strip())
        remote = run_git(["ls-remote", "--exit-code", "origin", target_ref]).stdout.split()
        if remote != [pushed_sha, target_ref]:
            raise SystemExit(f"Remote verification failed for {target_ref} and commit {pushed_sha}.")
        print(f"[git_sync] Verified {pushed_sha} on origin/{args.branch} at {timestamp}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(exc.stdout or "", end="", file=sys.stderr)
        print(exc.stderr or "", end="", file=sys.stderr)
        raise SystemExit(str(exc)) from exc
