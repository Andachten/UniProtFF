"""Electronic-state evidence and comparable spin-screen plans."""

from __future__ import annotations

from collections.abc import Mapping

import gemmi

_TRANSITION_GROUPS = {
    symbol: group
    for period in (
        ("Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"),
        ("Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd"),
        ("Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"),
    )
    for group, symbol in enumerate(period, start=3)
}
_OXIDATION_EVIDENCE = {"user oxidation-state override", "deposited atom or CCD charge", "common ion"}


def advise_electronic_state(cluster: Mapping) -> dict:
    """Translate structural evidence into hypotheses without assigning unseen spin states."""
    evidence = cluster.get("electronic_state") or {}
    metals = evidence.get("metals", ())
    charge = cluster["charge"]
    spin = cluster["multiplicity"]
    electrons = evidence.get("electron_count")
    if electrons is None and cluster.get("atoms"):
        electrons = sum(gemmi.Element(atom["element"]).atomic_number for atom in cluster["atoms"]) - charge

    def parity_compatible(candidate: int) -> bool:
        if electrons is None:
            return True
        unpaired = candidate - 1
        return 0 <= unpaired <= electrons and (electrons - unpaired) % 2 == 0

    issues, sites = [], []
    needs_complete_charge = evidence.get("charge_source") == "sum of template formal charges"
    explicit_spin = evidence.get("spin_source") == "user override"
    coupled = len(metals) > 1 or bool(evidence.get("ligand_radical_electrons"))
    for metal in metals:
        element = metal["element"]
        label = f"{element} at input atom {metal['model_atom_index']}"
        oxidation = metal.get("oxidation_state")
        oxidation_source = metal.get("oxidation_source")
        provisional_oxidation = oxidation is None or metal.get("confidence") == "low"
        d_group = _TRANSITION_GROUPS.get(element)
        d_count = d_group - oxidation if d_group is not None and type(oxidation) is int else None
        if d_count is not None and not 0 <= d_count <= 10:
            d_count = None
        candidates = sorted(set(metal.get("multiplicity_candidates", ())))
        compatible = None if coupled else [candidate for candidate in candidates if parity_compatible(candidate)]
        if needs_complete_charge and provisional_oxidation:
            issues.append(f"{label} has a provisional oxidation state")
        if not explicit_spin and len(candidates) != 1:
            issues.append(f"{label} has unresolved spin candidates")
        if not explicit_spin and len(candidates) == 1 and compatible == []:
            issues.append(f"{label} spin candidate disagrees with the cluster electron count")
        sites.append({
            "element": element,
            "model_atom_index": metal["model_atom_index"],
            "oxidation_hypothesis": oxidation,
            "oxidation_source": oxidation_source,
            "oxidation_candidates": metal.get("oxidation_candidates", ()),
            "oxidation_is_provisional": provisional_oxidation,
            "nominal_d_electrons": d_count,
            "coordination_geometry": metal.get("geometry"),
            "coordination_rms_degrees": metal.get("geometry_rms_degrees"),
            "ligand_donors": metal.get("donors", ()),
            "site_spin_multiplicities": candidates,
            "cluster_parity_compatible_multiplicities": compatible,
        })
    if not explicit_spin and any(
        warning.get("code") == "parity_spin_guess" for warning in cluster.get("warnings", ())
    ):
        issues.append("spin was assigned from electron parity alone")
    if not parity_compatible(spin):
        issues.append("the declared multiplicity is incompatible with the cluster electron count")

    comparable = []
    if len(sites) == 1 and not coupled and not explicit_spin:
        site = sites[0]
        if (
            not site["oxidation_is_provisional"]
            and site["oxidation_source"] in _OXIDATION_EVIDENCE
            and len(site["cluster_parity_compatible_multiplicities"]) > 1
        ):
            comparable = site["cluster_parity_compatible_multiplicities"]

    return {
        "schema_version": 1,
        "status": "insufficient_evidence" if issues else "accepted_input",
        "charge": charge,
        "multiplicity": spin,
        "electron_count": electrons,
        "issues": issues,
        "evidence": evidence or {"source": "electron count and multiplicity declared in the cluster"},
        "site_hypotheses": sites,
        "same_charge_screen_multiplicities": comparable,
        "coupled_or_ligand_radical": coupled,
    }
