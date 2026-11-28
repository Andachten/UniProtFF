"""PSFGen worker for the project-local Python that provides its native extension."""

import json

from psfgen import PsfGen


def main():
    with open("psfgen-plan.json", encoding="utf-8") as handle:
        plan = json.load(handle)
    gen = PsfGen()
    for path in plan["topologies"]:
        gen.read_topology(path)
    for segment, residues, first, last, polymer in plan["segments"]:
        gen.add_segment(
            segment, first=first, last=last, pdbfile="empty.pdb",
            residues=list(map(tuple, residues)), auto_angles=polymer, auto_dihedrals=polymer,
        )
    for patch, targets in plan["patches"]:
        gen.patch(patch, [tuple(target) for target in targets])
    gen.regenerate_angles()
    gen.regenerate_dihedrals()
    for segment, residue, name, position in plan["coordinates"]:
        gen.set_position(segment, residue, name, position)
    gen.guess_coords()
    gen.write_psf("native.psf")
    gen.write_pdb("native.pdb")


if __name__ == "__main__":
    main()
