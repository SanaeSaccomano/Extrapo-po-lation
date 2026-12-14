"""Helper to build Jupyter notebooks from structured Python code."""

import json
import nbformat as nbf


def make_notebook(cells, metadata=None):
    """Create a notebook from a list of (kind, source) tuples.

    kind ∈ {"md", "code"}.
    """
    nb = nbf.v4.new_notebook()
    nb.cells = []
    for kind, source in cells:
        if kind == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(source))
        elif kind == "code":
            nb.cells.append(nbf.v4.new_code_cell(source))
        else:
            raise ValueError(f"Unknown kind {kind!r}")
    nb.metadata = metadata or {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.11"},
    }
    return nb


def save(nb, path):
    with open(path, "w") as f:
        nbf.write(nb, f)
