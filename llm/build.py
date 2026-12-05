"""Convert llm/src/*.py ("#%% md" / "#%%" cell format) into llm/*.ipynb, keeping outputs of unchanged cells.
Run from the repo root or llm/: python llm/build.py [name ...]"""
import sys, pathlib, nbformat
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from build import parse  # noqa: E402  (same cell format as the main notebooks)

def convert(src):
    out = HERE / (src.stem + ".ipynb")
    cells = parse(src)
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}
    if out.exists():
        old = nbformat.read(out, as_version=4)
        prev = {}
        for c in old.cells: prev.setdefault((c.cell_type, c.source), c)
        cells = [prev.get((c.cell_type, c.source), c) for c in cells]
        meta = {**meta, **old.metadata}
    nbformat.write(nbformat.v4.new_notebook(cells=cells, metadata=meta), out)
    print("built", out.name)

if __name__ == "__main__":
    names = sys.argv[1:] or [p.stem for p in sorted((HERE / "src").glob("*.py"))]
    for n in names: convert(HERE / "src" / f"{n}.py")
