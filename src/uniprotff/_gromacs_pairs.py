"""Write per-pair Coulomb scaling where a native model uses multiple 1–4 rules."""

from parmed.topologyobjects import NonbondedException, NonbondedExceptionType

from ._topology_openmm import KCAL_TO_KJ, SIGMA_TO_RMIN, exception_parameters


def use_native_14_parameters(structure, system):
    """Keep all active native pair exceptions, including CHARMM-specific LJ."""
    structure.adjusts.clear()
    structure.adjust_types.clear()
    for (i, j), (product, sigma, epsilon) in exception_parameters(system).items():
        if product == 0 and epsilon == 0:
            continue
        first, second = structure.atoms[i], structure.atoms[j]
        unscaled = first.charge * second.charge
        if not unscaled and product:
            raise ValueError("a native 1–4 charge product is incompatible with the exported atom charges")
        scale = product / unscaled if unscaled else 1.0
        terms = NonbondedExceptionType(sigma * 10 * SIGMA_TO_RMIN, epsilon / KCAL_TO_KJ, scale)
        structure.adjust_types.append(terms)
        structure.adjusts.append(NonbondedException(first, second, terms))
    structure.adjust_types.claim()


def with_explicit_14_charges(content: str, gromacs) -> str:
    """Replace ParmEd's inline type-1 pairs with GROMACS type-2 pairs."""
    molecules = iter(gromacs.split())
    section = None
    adjustments = {}
    result = []
    for line in content.splitlines(keepends=True):
        data = line.partition(";")[0].strip()
        if data.startswith("[") and data.endswith("]"):
            section = data[1:-1].strip()
            if section == "moleculetype":
                molecule, _ = next(molecules)
                adjustments = {
                    (min(row.atom1.idx, row.atom2.idx) + 1, max(row.atom1.idx, row.atom2.idx) + 1): row
                    for row in molecule.adjusts
                }
        elif section == "pairs" and data and adjustments:
            i, j, *_ = map(int, data.split()[:3])
            row = adjustments[min(i, j), max(i, j)]
            first, second = (row.atom1, row.atom2) if row.atom1.idx + 1 == i else (row.atom2, row.atom1)
            values = (row.type.chgscale, first.charge, second.charge, row.type.sigma / 10, row.type.epsilon * KCAL_TO_KJ)
            line = f"{i:7d} {j:6d}     2 " + " ".join(f"{value:.12g}" for value in values) + "\n"
        result.append(line)
    return "".join(result)
