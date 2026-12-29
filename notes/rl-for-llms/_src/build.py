"""Build the RL-for-LLMs notebooks from their Markdown sources.

Each ``NN-*.md`` file in this directory is converted to a Jupyter notebook
with jupytext, executed top-to-bottom with nbclient (so every figure and
number in the published notebook comes from a real run), and written to the
parent directory, where Quarto renders it as-is (Quarto does not re-execute
.ipynb files).

Usage (from the repo root):
    python notes/rl-for-llms/_src/build.py            # build all
    python notes/rl-for-llms/_src/build.py 03 05      # build by prefix
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient

SRC = Path(__file__).resolve().parent
OUT = SRC.parent
KERNEL = {"name": "python3", "display_name": "Python 3", "language": "python"}


def build(md: Path) -> Path:
    # Force jupytext's plain Markdown reader: Quarto callouts (":::") would otherwise
    # be auto-detected as Pandoc Markdown, which needs a separate pandoc install.
    nb = jupytext.read(md, fmt="md:markdown")
    nb.metadata.pop("jupytext", None)
    nb.metadata["kernelspec"] = KERNEL
    nb.metadata["language_info"] = {"name": "python"}
    t0 = time.time()
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(SRC)}}).execute()
    out = OUT / (md.stem + ".ipynb")
    nbformat.write(nb, out)
    print(f"built {out.name} in {time.time() - t0:.1f}s")
    return out


def main(prefixes: list[str]) -> None:
    sources = sorted(p for p in SRC.glob("[0-9][0-9]-*.md"))
    if prefixes:
        sources = [p for p in sources if any(p.name.startswith(x) for x in prefixes)]
    if not sources:
        sys.exit("no matching sources")
    for md in sources:
        build(md)


if __name__ == "__main__":
    main(sys.argv[1:])
