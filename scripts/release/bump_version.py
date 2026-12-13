import argparse
import os
import subprocess
import sys

try:
    from packaging.version import InvalidVersion, Version
except ImportError:
    print("Error: 'packaging' library not found. Install it with 'pip install packaging'.")
    sys.exit(1)


def run_git(args: list[str]) -> str | None:
    """Run a git command and return the output."""
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.PIPE).decode().strip()
    except subprocess.CalledProcessError:
        return None


def get_latest_tag() -> str | None:
    """Get the latest tag from git."""
    return run_git(["describe", "--tags", "--abbrev=0"])


def is_current_commit_tagged() -> str | None:
    """Check if the current commit is already tagged."""
    return run_git(["describe", "--tags", "--exact-match"])


def bump_version(current_ver: Version, branch: str) -> str:
    """Calculate the next version based on branch."""
    if branch == "stable":
        return f"{current_ver.major}.{current_ver.minor + 1}.0"
    if branch == "dev":
        return f"{current_ver.major}.{current_ver.minor}.{current_ver.micro + 1}"
    msg = f"Branch '{branch}' not configured for auto-bump."
    raise ValueError(msg)


def _resolve_branch() -> str:
    branch = os.environ.get("GITHUB_REF_NAME") or run_git(["rev-parse", "--abbrev-ref", "HEAD"]) or "unknown"
    if branch == "HEAD":
        branch = os.environ.get("MANUAL_BRANCH_OVERRIDE", branch)
    return branch


def _tag_release(new_tag: str, *, dry_run: bool) -> None:
    if dry_run:
        print(f"[DRY RUN] Would execute: git tag -a {new_tag} -m 'Auto-bump to {new_tag}'")
        print(f"[DRY RUN] Would execute: git push origin {new_tag}")
        return
    if os.environ.get("GITHUB_ACTIONS"):
        subprocess.run(["git", "config", "user.name", "github-actions[bot]"], check=True)
        subprocess.run(["git", "config", "user.email", "github-actions[bot]@users.noreply.github.com"], check=True)
    print(f"Creating tag {new_tag}...")
    subprocess.run(["git", "tag", "-a", new_tag, "-m", f"Auto-bump to {new_tag}"], check=True)
    print(f"Pushing tag {new_tag}...")
    subprocess.run(["git", "push", "origin", new_tag], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bump version based on branch.")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without executing.")
    args = parser.parse_args()

    branch = _resolve_branch()
    print(f"Current branch: {branch}")
    if branch not in {"dev", "stable"}:
        print(f"Skipping version bump for branch '{branch}'. Only 'dev' and 'stable' are supported.")
        sys.exit(0)

    existing_tag = is_current_commit_tagged()
    if existing_tag:
        print(f"Commit is already tagged as '{existing_tag}'. Skipping bump.")
        sys.exit(0)

    latest_tag = get_latest_tag()
    if latest_tag:
        print(f"Latest tag found: {latest_tag}")
        try:
            current_ver = Version(latest_tag.lstrip("v"))
        except InvalidVersion:
            print(f"Error: Latest tag '{latest_tag}' is not a valid version.")
            sys.exit(1)
    else:
        print("No tags found. Starting at 0.0.0")
        current_ver = Version("0.0.0")

    try:
        new_ver_str = bump_version(current_ver, branch)
    except ValueError as exc:
        print(str(exc))
        sys.exit(1)

    new_tag = f"v{new_ver_str}"
    print(f"Bumping version: {current_ver} -> {new_ver_str} ({new_tag})")
    try:
        _tag_release(new_tag, dry_run=args.dry_run)
    except subprocess.CalledProcessError as exc:
        print(f"Error creating/pushing tag: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
