"""Build the files handed in to the teacher (local only, never committed).

Needs git-ignored files: authors.local.txt and teacher.local.txt (one name per line), and local/ with
the translated notebook sources and assessment texts. Writes the notebook, video and positions of one recording to
its folder in submission/.

Usage:
    uv run python scripts/build_submission.py loaded              # assessment marked as a draft
    uv run python scripts/build_submission.py loaded --reviewed   # after the team has checked the frames
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_notebook import build

LOCAL = ROOT / "local"


def names(filename):
    lines = (ROOT / filename).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def assessment_table(name, text):
    data = pd.read_csv(ROOT / "results" / name / "manual_assessment.csv")
    rows = [text["header"], "|---|---:|---:|---:|---|"]
    rows += [f"| {text['frame']}{r.frame} | {r.correct} | {r.wrong} | {r.missing} | {note} |"
             for r, note in zip(data.itertuples(), text[name]["notes"], strict=True)]
    total = data[["correct", "wrong", "missing"]].sum()
    share = f"{total.correct / total.sum():.1%}".replace(".", ",")
    rows.append(f"| **{text['total']}** | **{total.correct}** | **{total.wrong}** | **{total.missing}** | "
                f"**{text['share']} = {share}** |")
    return "\n".join(f"# {row}" for row in rows).removeprefix("# ")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="name of the recording, e.g. empty_bar or loaded")
    parser.add_argument("--reviewed", action="store_true", help="the team has checked the frames")
    args = parser.parse_args()
    authors = names("authors.local.txt")
    text = json.loads((LOCAL / "assessment_texts.json").read_text(encoding="utf-8"))
    draft = "" if args.reviewed else text["draft"]
    source = (LOCAL / f"notebook_pl_{args.name}.py").read_text(encoding="utf-8")
    for key, value in {"AUTHORS": ", ".join(authors), "TEACHER": ", ".join(names("teacher.local.txt")),
                       "ASSESSMENT": assessment_table(args.name, text), "DRAFT": draft}.items():
        source = source.replace("{{" + key + "}}", value)
    work = ROOT / "output" / args.name / "submission_run"
    out = ROOT / "submission" / text[args.name]["folder"]
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "data" / "raw" / f"{args.name}.mp4", work / "nagranie.mp4")
    if (ROOT / "data" / "raw" / "models").is_dir():
        shutil.copytree(ROOT / "data" / "raw" / "models", work / "modele", dirs_exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    surnames = "_".join(author.split()[-1] for author in authors)
    build(source, out / f"Analiza_nagrania_B_{surnames}.ipynb", work)
    for name in ("wynik_h264.mp4", "pozycje.csv"):
        shutil.copy(work / name, out / name)


if __name__ == "__main__":
    main()
