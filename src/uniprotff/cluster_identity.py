"""Bind zero-based fitted parameter indices to a specific cluster atom order."""

from __future__ import annotations

from collections.abc import Mapping

from .storage import fingerprint


_ATOM_FIELDS = ("element", "name", "role", "residue", "source", "qm_index", "parent_qm_index",
                "cap_group", "formal_charge", "explicit_h_count", "radical_electrons")
# These pairs predate explicit bindings. The fingerprints cover their ordered
# atom identities and complete parameter documents, including provenance.
_LEGACY_PAIRS = frozenset({
    # Ferrocene, ff19SB and CHARMM36m.
    "3dc905930a83e129659b43370affb87bc0beb0cd0633533bdaaa592c04b6dffc",
    "0a479a37208d7145465916ff3a4a9a217c95a3d4de845116353a4dee79347db9",
    # Lys isopeptide production and capped fits in catalog r1, both families.
    "184a4ee0bcdc8c68693f590041c4aa555023a0fac39a837c0aa7dfc6efcb4ad5",
    "d83ef31fc67d3cb45bdf6b5c28f774c23e3fd425a607eb1fc4f694dc85d12827",
    "9c11aafce02e5a799d707cb14f152e2eae14b4b66f58092e7e5cfc7e6dbd3a85",
    "e7ca57626f73f0f1a92e16ccdcd3b807c929b6253b35768dfff6e91a5e5a234e",
    # Zinc tetrathiolate with the registered optimized cluster.
    "1a718afb0ef9263a61fab5faa47dea7be41cbfa982e04457f89b96c6fb580c61",
    "b661dd38446d2a0030906eacb32fd8f75623d1773862118f6fdfd5ecabd16d72",
    # 1CKT and 7V3T with the original acceptance-run assembly clusters.
    "f0128ca0bba9be3e42efa311f0550dd1c0b069ddcb26518f3a4af7f7d6378d16",
    "7c4607d6253d61c654e673e5fcb4d26376e2e981469e092a9b3734ecd047a4fe",
    "dae88ab7276e1080e768dc67da78dc616643d68fa3b72a4d65494e82fe6c4c7a",
    "d32c36064820d119e7a4c30b136249e0dc3cff9c9388c9d89e50d33414282103",
    # ACE–Ala–NME CMAP with the recorded capped Ala cluster.
    "50f619f4729cdc77b2ff9b4d7431965f3a3d741ecd111309797a011fbfd27707",
    "39e1b4cd319965e857a8f5356b975ef3b179fb99d353b87e39329872810008e5",
})


def cluster_binding(cluster: Mapping, *, atom_count: int | None = None) -> dict:
    """Describe the ordered atoms and chemical graph used to author a patch."""
    atoms = cluster["atoms"]
    count = len(atoms) if atom_count is None else atom_count
    identities = []
    for atom in atoms[:count]:
        identity = {key: atom.get(key) for key in _ATOM_FIELDS}
        if not atom.get("source") and not (atom.get("name") and atom.get("residue")):
            coordinates = atom.get("position_angstrom")
            if coordinates is not None:
                identity["position_angstrom"] = [float(value) for value in coordinates]
        identities.append(identity)

    # Include any edge touching the fitted group. Appending independent
    # template components leaves this portion of the graph unchanged.
    bonds = [
        (sorted(bond["atoms"]), bond.get("kind", "covalent"), bond.get("order"))
        for bond in cluster.get("bonds", ())
        if min(bond["atoms"]) < count
    ]
    bonds.sort(key=lambda bond: bond[0])
    return {
        "atom_count": count,
        "sha256": fingerprint({
            "atoms": identities,
            "bonds": bonds,
            "source_sha256": cluster.get("source_sha256"),
            "model": cluster.get("model"),
            "charge": cluster.get("charge"),
            "multiplicity": cluster.get("multiplicity"),
        }),
    }


def bound_atom_count(cluster: Mapping, parameters: Mapping) -> int:
    """Check the fitted atom order before any patch terms can be applied."""
    size = len(cluster["atoms"])
    if "cluster_binding" not in parameters:
        if fingerprint([cluster_binding(cluster), parameters]) in _LEGACY_PAIRS:
            return size
        raise ValueError("fitted parameters lack a cluster binding. Refit with the original ordered cluster")

    binding = parameters["cluster_binding"]
    count = binding.get("atom_count") if isinstance(binding, Mapping) else None
    if type(count) is not int or not 0 < count <= size:
        raise ValueError("fitted parameters declare an invalid cluster binding atom count")
    if count < size and (
        not cluster.get("automatic_component_maps")
        or any((parent := atom.get("parent_qm_index")) is not None and parent < count
               for atom in cluster["atoms"][count:])
    ):
        raise ValueError("fitted parameters require the bound cluster or independent appended template components")
    if binding != cluster_binding(cluster, atom_count=count):
        raise ValueError("fitted parameters do not match the ordered atom identities and graph of the cluster")
    return count
