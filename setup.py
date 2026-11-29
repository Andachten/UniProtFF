"""Include companion parameter, model and example files in a standard wheel."""

from collections import defaultdict
from pathlib import Path

from setuptools import setup


root = Path(__file__).resolve().parent
data_files = defaultdict(list)
files = [
    *(p for folder in ("parameters", "models") for p in (root / folder).rglob("*")
      if p.is_file() and "__pycache__" not in p.parts),
    *(root / "examples" / name for name in ("ala-tripeptide.pdb", "gap-1aki.cif")),
    root / "docs/install.md",
]
for source in sorted(files):
    if not source.is_file():
        continue
    path = source.relative_to(root)
    destination = (Path("share/uniprotff") / path.parent).as_posix()
    data_files[destination].append(path.as_posix())

setup(data_files=sorted(data_files.items()))
