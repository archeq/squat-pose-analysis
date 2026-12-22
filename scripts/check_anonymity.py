"""Check that nothing git would publish contains names, local paths or footage.

Names come from the git-ignored *.local.txt files, so they never appear in the repository.

Usage:
    uv run python scripts/check_anonymity.py
"""

import gzip
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_PATH = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+\w|/home/\w+|/Users/\w+")
FOOTAGE = {".mp4", ".mov", ".avi", ".mkv", ".jpg", ".jpeg"}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout


def fold(text):
    """Lower case without diacritics, so that a name is found in either spelling."""
    text = unicodedata.normalize("NFKD", text.casefold().replace("ł", "l"))
    return "".join(c for c in text if not unicodedata.combining(c))


def name_finder(words):
    """Match names at the start of a word; an underscore or a digit also separates words."""
    pattern = re.compile("|".join(rf"(?<![^\W\d_]){re.escape(fold(w))}" for w in sorted(words)))
    return lambda text: bool(pattern.search(fold(text)))


def content_text(name, data):
    if name.endswith(".png"):
        return ""
    if name.endswith(".gz"):
        data = gzip.decompress(data)
    return data.decode("utf-8", errors="ignore")


def history():
    """(path, content) of every file version in every commit."""
    for line in git("rev-list", "--objects", "--all").splitlines():
        sha, _, path = line.partition(" ")
        if path and git("cat-file", "-t", sha).strip() == "blob":
            yield path, subprocess.run(["git", "cat-file", "blob", sha], cwd=ROOT, check=True,
                                       capture_output=True).stdout


def main():
    words = {w for f in ROOT.glob("*.local.txt") for w in f.read_text(encoding="utf-8").split()}
    if not words:
        sys.exit("No names in *.local.txt files, so there is nothing to check against.")
    has_name = name_finder(words)
    problems = []
    published = git("ls-files", "--cached", "--others", "--exclude-standard", "-z").split("\0")[:-1]
    for rel in published:
        path = ROOT / rel
        if not path.is_file():
            continue
        if path.suffix.lower() in FOOTAGE:
            problems.append(f"{rel}: footage or a photo")
        text = rel + "\n" + content_text(rel, path.read_bytes())
        if has_name(text):
            problems.append(f"{rel}: contains a name")
        if LOCAL_PATH.search(text):
            problems.append(f"{rel}: contains a local path")
        if '"image/jpeg"' in text and path.suffix == ".ipynb":
            problems.append(f"{rel}: contains a JPEG output, possibly footage")
    if has_name(git("log", "--all", "--format=%an %ae %cn %ce %B")):
        problems.append("git history: an author or a commit message contains a name")
    for rel, data in history():
        if Path(rel).suffix.lower() in FOOTAGE:
            problems.append(f"git history: {rel} is footage or a photo")
        elif has_name(rel + "\n" + content_text(rel, data)):
            problems.append(f"git history: {rel} contains a name")
    if problems:
        sys.exit("Anonymity check FAILED:\n" + "\n".join(f"  - {p}" for p in problems))
    print(f"Anonymity check passed ({len(published)} files and the git history).")


if __name__ == "__main__":
    main()
