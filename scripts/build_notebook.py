"""Build and execute the notebooks from their percent-format sources.

Usage:
    uv run python scripts/build_notebook.py            # all notebooks
    uv run python scripts/build_notebook.py loaded     # one of them
"""

import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def parse(source):
    """Split on `# %%` markers; `# %% [markdown]` cells are commented text.

    `# %% include <path>` becomes a code cell with the content of that repository file.
    """
    cells = []
    for block in re.split(r"^# %%", source, flags=re.MULTILINE)[1:]:
        head, _, body = block.partition("\n")
        head, body = head.strip(), body.strip("\n")
        if head == "[markdown]":
            text = "\n".join(re.sub(r"^# ?", "", line) for line in body.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(text))
        elif head.startswith("include "):
            code = (ROOT / head.removeprefix("include ")).read_text(encoding="utf-8").strip()
            cells.append(nbformat.v4.new_code_cell(code))
        else:
            cells.append(nbformat.v4.new_code_cell(body))
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i}"
    return cells


def build(source, target, workdir):
    notebook = nbformat.v4.new_notebook(cells=parse(source))
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                       "language": "python"}
    NotebookClient(notebook, timeout=900, resources={"metadata": {"path": str(workdir)}}).execute()
    for cell in notebook.cells:
        cell.metadata.pop("execution", None)
        if cell.cell_type == "code":  # native MediaPipe logs carry no information for the reader
            cell.outputs = [o for o in cell.outputs if o.get("name") != "stderr"]
    target.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, target)
    print(f"Wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    folder = ROOT / "notebooks"
    for name in sys.argv[1:] or sorted(path.stem for path in folder.glob("*.py")):
        build((folder / f"{name}.py").read_text(encoding="utf-8"), folder / f"{name}.ipynb", folder)
