# UniProtFF

UniProtFF prepares biomolecular structures for force-field fitting and molecular dynamics. It maps nonstandard residues, covalent links, glycans and metal sites, uses ORCA for quantum calculations, and validates systems before exporting OpenMM, GROMACS and Amber topologies. Standard builds use ff19SB with OPC water or CHARMM36m with CHARMM-modified TIP3P.

## Install

Use Python 3.12 or newer in an environment of your choice.

```bash
python -m pip install uniprotff
uniprotff config
uniprotff doctor --verify
```

The configuration wizard helps locate optional local tools such as GROMACS 2026.4, ORCA and Amber 26. An OpenMM system can be built with the Python dependencies.

```bash
uniprotff show structure.cif
uniprotff build structure.cif --ff ff19sb -o runs/my-system
```

Install `uniprotff[gap]` for internal protein gap repair. Run `uniprotff models esm2 --download` to fetch the sequence encoder, then run `uniprotff repair-gaps structure.cif -o repaired.cif`.

The installation and migration guide ships with the wheel. The `Install guide` line from `uniprotff doctor` gives its local path. The source archive includes the test fixtures and model training scripts.
