"""Route CHARMM histidine patches using the realized ring proton positions."""

from __future__ import annotations

from openmm.app.internal import compiled

_VARIANTS = {frozenset({"HD1"}): "HSD", frozenset({"HE2"}): "HSE", frozenset({"HD1", "HE2"}): "HSP"}
_HISTIDINES = {"HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP"}


def register_charmm_histidines(forcefield) -> None:
    """Prefer native equivalents of the declared histidine state at either terminus."""
    variants = {}
    for name in _VARIANTS.values():
        base = forcefield._templates[name]
        options = [base]
        allowed = sorted(patch for patch, index in forcefield._templatePatches[name]
                         if index == 0 and patch.startswith(("NTER_", "CTER_")))
        for patch in allowed:
            options.extend(forcefield._patches[patch].createPatchedTemplates([base]))
        if len(allowed) == 2:
            first = forcefield._patches[allowed[0]].createPatchedTemplates([base])
            options.extend(forcefield._patches[allowed[1]].createPatchedTemplates(first))
        variants[name] = options

    def match(ff, residue, neighbors, ignore_external_bonds, ignore_extra_particles):
        if residue.name not in _HISTIDINES:
            return None
        actual_names = {atom.name for atom in residue.atoms()}
        family = _VARIANTS.get(frozenset(actual_names & {"HD1", "HE2"}))
        if family is None:
            return None
        matches = []
        for template in variants[family]:
            if compiled.matchResidueToTemplate(residue, template, neighbors, ignore_external_bonds,
                                               ignore_extra_particles) is not None:
                matches.append(template)
        if len(matches) > 1:
            exact = [template for template in matches if actual_names == {atom.name for atom in template.atoms}]
            if len(exact) == 1:
                return exact[0]
            raise ValueError(f"ambiguous native CHARMM histidine terminal state at {residue.chain.id}:{residue.id}")
        return matches[0] if matches else None

    forcefield.registerTemplateMatcher(match)
