"""Use released Amber templates for annotated, reduced bis-His c-type hemes."""

from __future__ import annotations

from collections import defaultdict
from math import dist, isfinite
from pathlib import Path

import gemmi
import numpy as np
import openmm as mm
from openmm import unit
from parmed.amber import AmberOFFLibrary

from ._topology_openmm import exception_parameters, parmed_structure, particle_parameters
from .storage import digest_file, write_json


_AUTHOR = "https://doi.org/10.1002/pro.5113"
_ACID_STATES = {"ASP":("HD2","ASH"),"GLU":("HE2","GLH")}
_CYS_RINGS = {
    "CAB": {"CB":"CBB2","SG":"SGB2","HB2":"HB2B","HB3":"HB3B"},
    "CAC": {"CB":"CBC1","SG":"SGC1","HB2":"HB2C","HB3":"HB3C"},
}
_PROPS = {letter: {f"C{carbon}{letter}": f"C{carbon}" for carbon in "ABG"} |
                   {f"O{number}{letter}":f"O{number}" for number in "12"}
          for letter in "AD"}


def _residue_key(address):
    return address.chain_name, str(address.res_id.seqid), address.res_id.name


def _key(chain, residue):
    return chain.name, str(residue.seqid), residue.name


def _xyz(site):
    return site.pos.x, site.pos.y, site.pos.z


def identify_c_type_heme(source, model_number=1):
    """Require the deposited CAB/CAC thioethers and exactly two HE-bound His NE2 sites."""
    structure = gemmi.read_structure(str(source))
    if not 1 <= model_number <= len(structure):
        raise ValueError("choose a deposited one-based structural model")
    model = structure[model_number-1]
    residues = {_key(chain,residue):residue for chain in model for residue in chain}
    source_atoms = {}
    for index,(chain,residue,atom) in enumerate(
        ((ch,r,a) for ch in model for r in ch for a in r),start=1,
    ):
        key = (*_key(chain,residue),atom.name)
        if atom.altloc != "\0" or key in source_atoms:
            raise ValueError("the native c-heme model requires unambiguous selected atom records")
        source_atoms[key] = {"chain":key[0],"residue":key[1],"resname":key[2],"atom":key[3],
                             "model":model_number,"model_atom_index":index,"serial":atom.serial,
                             "position_angstrom":list(_xyz(atom))}
    sequence = [_key(chain,residue) for chain in model for residue in chain
                if gemmi.find_tabulated_residue(residue.name).is_amino_acid()]
    location = {key:index for index,key in enumerate(sequence)}
    declared = defaultdict(list)
    for connection in structure.connections:
        if connection.type not in {gemmi.ConnectionType.MetalC,gemmi.ConnectionType.Covale}:
            continue
        first,second = connection.partner1,connection.partner2
        if second.res_id.name=="HEC":
            first,second = second,first
        if first.res_id.name=="HEC":
            if connection.asu != gemmi.Asu.Same:
                raise ValueError("a c-heme link to a symmetry mate requires the corresponding biological assembly")
            declared[_residue_key(first)].append((first.atom_name,_residue_key(second),second.atom_name,connection.type.name))
    sites = []
    claimed_residues=set()
    for heme in residues:
        if heme[2]!="HEC":
            continue
        rows = declared[heme]
        sulfur = {name:other for name,other,atom,kind in rows if kind=="Covale" and other[2]=="CYS" and atom=="SG"}
        axial = {other for name,other,atom,kind in rows if kind=="MetalC" and other[2]=="HIS" and name=="FE" and atom=="NE2"}
        if set(sulfur)!=set(_CYS_RINGS) or len(axial)!=2 or len(rows)!=4 or len(set(sulfur.values()))!=2:
            raise ValueError(f"{heme}: requires exactly two annotated Cys thioethers and two His NE2 axial links")
        b,c = (location[sulfur[ring]] for ring in ("CAB","CAC"))
        if c!=b+3 or c+1>=len(sequence) or sequence[c+1] not in axial or len({key[0] for key in axial | set(sulfur.values())})!=1:
            raise ValueError(f"{heme}: the Cys–X–X–Cys–His motif does not identify the proximal native axial ligand")
        proximal = sequence[c+1]
        distal, = axial-{proximal}
        involved = {heme,proximal,distal,*sulfur.values()}
        if claimed_residues & involved:
            raise ValueError("native template sites must have distinct linked residues")
        claimed_residues.update(involved)
        report=[]
        for core,partner,atom,kind in rows:
            first,second=(source_atoms[(*heme,core)],source_atoms[(*partner,atom)])
            distance=dist(first["position_angstrom"],second["position_angstrom"])
            bounds=(1.65,2.10) if kind=="Covale" else (1.65,2.40)
            if not bounds[0]<=distance<=bounds[1]:
                raise ValueError(f"{heme}: implausible deposited {kind} geometry {distance:g} Å")
            report.append({"source":[first,second],"kind":"thioether" if kind=="Covale" else "axial_coordination",
                           "distance_angstrom":distance})
        sites.append({"heme":heme,"cys":sulfur,"proximal":proximal,"distal":distal,"connections":report})
    if not sites:
        raise ValueError("the deposition contains no validated c-type heme sites")
    return model, sequence, source_atoms, sites


def _native_parameters(amber):
    parent=amber/"dat/leap"
    package=list((amber/"lib").glob("python*/site-packages/proprep/forcefield_params/redox_centers/heme/bis_his_c_type"))
    if len(package)!=1:
        raise ValueError("the selected AmberTools release does not supply one unambiguous native c-heme library")
    directory=package[0]/"reduced/low_spin"
    prefix="Guberman_Reduced_HisHisLigated_c-heme"
    inputs = [package[0]/"metadata.json",parent/"lib/conste.lib",parent/"parm/frcmod.conste",
              directory/f"{prefix}.lib",directory/f"{prefix}.frcmod",parent/"parm/frcmod.constph"]
    if missing := [str(path) for path in inputs if not path.is_file()]:
        raise ValueError(f"the complete published c-heme library is missing: {missing}")
    return inputs


def _append_residue(chain, name, index, atoms):
    residue=gemmi.Residue()
    residue.name,residue.seqid,residue.het_flag = name,gemmi.SeqId(index," "),"A" if chain.name=="A" else "H"
    for atom in atoms:
        residue.add_atom(atom)
    chain.add_residue(residue)


def prepare_c_type_heme_leap(source, work, *, oxidation_evidence, model_number=1,
                             ionize_modeled_acids=False, solution_ph=None):
    """Stage a native reduced Fe(II) c-heme LEaP recipe and a bijective deposited atom map."""
    from ._glycosylation import _amber_environment
    from .preparation import _terminal_oxt

    source,work=Path(source).resolve(),Path(work).resolve()
    if not isinstance(oxidation_evidence,str) or not oxidation_evidence.strip():
        raise ValueError("provide the source evidence for the fully reduced Fe(II) state")
    if ionize_modeled_acids and (solution_ph is None or not isfinite(solution_ph) or not 6.5<=solution_ph<=8.0):
        raise ValueError("explicit ionization of modeled carboxyl protons requires a near-neutral solution pH")
    model,sequence,source_atoms,sites=identify_c_type_heme(source,model_number)
    if len({key[0] for key in sequence})!=1:
        raise ValueError("the native c-heme adapter currently stages one protein chain")
    input_residues={_key(chain,residue):residue for chain in model for residue in chain}
    if input_residues.keys() != set(sequence) | {site["heme"] for site in sites}:
        raise ValueError("the native c-heme adapter requires one complete protein with its annotated c-type hemes")
    amber,env=_amber_environment()
    inputs=_native_parameters(amber)
    library=AmberOFFLibrary.parse(str(inputs[3]))
    special={r:code for site in sites for r,code in ((site["proximal"],"PHR"),(site["distal"],"DHR"),
                                                   *((key,"CYO") for key in site["cys"].values()))}
    peptide=gemmi.Chain("A")
    linkage_chain=gemmi.Chain("H")
    identities={}
    native_source={}
    excluded=[]
    added=[]
    for seq,key in enumerate(sequence,start=1):
        native_source[key]=seq
        name=special.get(key,key[2])
        atoms=[]
        acid,protonated=_ACID_STATES.get(name,(None,None))
        if acid and not ionize_modeled_acids and any(atom.name==acid for atom in input_residues[key]):
            name=protonated
        for site in input_residues[key]:
            if ionize_modeled_acids and site.name==acid:
                excluded.append({**source_atoms[(*key,site.name)],"reason":"fixed ionized carboxyl model at stated pH"})
                continue
            if name=="CYO" and site.name not in {"N","CA","C","O","H","HN","HA"}:
                continue
            placed=site.clone()
            placed.name={"HN":"H","HT1":"H1","HT2":"H2","HT3":"H3"}.get(site.name,site.name)
            atoms.append(placed)
            identities[(seq,placed.name)]=source_atoms[(*key,site.name)]
        if seq==len(sequence) and not any(atom.name=="OXT" for atom in atoms):
            atom=gemmi.Atom()
            atom.name,atom.element,atom.pos="OXT",gemmi.Element("O"),gemmi.Position(*_terminal_oxt(atoms))
            atoms.append(atom)
            added.append({"chain":key[0],"residue":key[1],"resname":key[2],"atom":"OXT",
                          "reason":"planar carboxylate placement from observed CA, C and O","position_angstrom":list(_xyz(atom))})
        _append_residue(peptide,name,seq,atoms)
    bonds=[]
    for offset,site in enumerate(sites,start=0):
        heme,prop_a,prop_d=(len(sequence)+3*offset+i for i in (1,2,3))
        native_source[site["heme"]]=heme
        part={"AD":[],"A":[],"D":[]}
        for atom in input_residues[site["heme"]]:
            letter=next((k for k,mapper in _PROPS.items() if atom.name in mapper),"AD")
            index={"AD":heme,"A":prop_a,"D":prop_d}[letter]
            placed=atom.clone()
            placed.name=_PROPS.get(letter,{}).get(atom.name,atom.name)
            identities[(index,placed.name)]=source_atoms[(*site["heme"],atom.name)]
            part[letter].append(placed)
        for label,cysteine in site["cys"].items():
            for atom in input_residues[cysteine]:
                if atom.name not in _CYS_RINGS[label]:
                    continue
                copy=atom.clone()
                copy.name=_CYS_RINGS[label][atom.name]
                part["AD"].append(copy)
                identities[(heme,copy.name)]=source_atoms[(*cysteine,atom.name)]
            bonds.append(((native_source[cysteine],"CA"),(heme,_CYS_RINGS[label]["CB"])))
        expected={atom.name for atom in library["HCR"].atoms}
        if set(a.name for a in part["AD"])-expected:
            raise ValueError(f"the deposited core atom names do not match HCR at {site['heme']}")
        for seq,name,piece in ((heme,"HCR","AD"),(prop_a,"PRN","A"),(prop_d,"PRN","D")):
            _append_residue(linkage_chain,name,seq,part[piece])
        bonds.extend((((heme,"C2A"),(prop_a,"CA")),((heme,"C3D"),(prop_d,"CA"))))
        bonds.extend((((heme,"FE"),(native_source[site[position]],"NE2")) for position in ("proximal","distal")))
    if (len(identities)+len(excluded)!=len(source_atoms)
        or {row["model_atom_index"] for row in [*identities.values(),*excluded]}!=set(range(1,len(source_atoms)+1))):
        raise ValueError("the released c-heme mapping could not represent every deposited atom uniquely")

    # The redox-specific histidine OFF entries omit peptide head/tail declarations.
    for i,key in enumerate(sequence,start=1):
        if special.get(key) in {"DHR","PHR"} and (i==1 or i==len(sequence)):
            raise ValueError("the internal redox histidine template requires both peptide neighbors")
    for i,(left,right) in enumerate(zip(sequence,sequence[1:]),start=1):
        if any(special.get(key) in {"DHR","PHR"} for key in (left,right)):
            bonds.append(((i,"C"),(i+1,"N")))

    staged=gemmi.Structure()
    m=gemmi.Model(1)
    m.add_chain(peptide)
    m.add_chain(linkage_chain)
    staged.add_model(m)
    staged.assign_serial_numbers()
    work.mkdir(parents=True,exist_ok=True)
    staged.write_pdb(str(work/"observed.pdb"))
    atom_types=" ".join("{ "+' '.join(f'\"{tag}\"' for tag in (f"T{i}","N","sp3"))+" }" for i in range(1,7))
    setup=(
        "source leaprc.constph\nsource leaprc.conste\nsource leaprc.gaff\n"
        "source leaprc.protein.ff19SB\nsource leaprc.water.opc\n"
        f"addAtomTypes {{ {{ \"M8\" \"Fe\" \"sp3\" }} {atom_types} }}\n"
        f"loadOff {inputs[3]}\nloadAmberParams {inputs[4]}\n"
    )
    recipe=["m=loadPdb observed.pdb"]+[f"bond m.{i}.{a} m.{j}.{b}" for (i,a),(j,b) in bonds]
    (work/"bonds.leap").write_text("\n".join(recipe)+"\n")
    report={"schema_version":1,"source":str(source),"source_sha256":digest_file(source),"source_model":model_number,
            "forcefield":"Amber ff19SB with official AmberTools conste and c-heme parameters","water_model":"OPC",
            "redox_state":"fully reduced Fe(II) low-spin singlet","redox_evidence":oxidation_evidence,
            "library_citation":_AUTHOR,"library_sources_sha256":{str(path):digest_file(path) for path in inputs},
            "solution_ph":solution_ph,"excluded_modeled_protons":excluded,"added_atoms":added,
            "site_count":len(sites),"sites":sites,
            "source_atoms":[{"leap_residue":seq,"leap_atom":name,**record} for (seq,name),record in sorted(identities.items())]}
    write_json(work/"c-heme-preparation.json",report)
    return amber,env,setup,identities,report,len(sequence)+3*len(sites)


def assemble_c_type_heme_amber(
    source, work, *, oxidation_evidence, model_number=1, ionize_modeled_acids=False, solution_ph=None,
    padding_nm=None, ionic_strength_molar=0.0, cutoff_nm=1.0,
):
    """Assemble an exact native c-heme ff19SB/OPC model and verify its deposited links."""
    from ._glycosylation import _amber_model

    work=Path(work).resolve()
    amber,env,recipe,identities,report,num_residues=prepare_c_type_heme_leap(
        source,work,oxidation_evidence=oxidation_evidence,model_number=model_number,
        ionize_modeled_acids=ionize_modeled_acids,solution_ph=solution_ph,
    )
    ir,native,names,charge=_amber_model(work,amber,env,num_residues,padding_nm,ionic_strength_molar,
                                       True,"Na+","Cl-",cutoff_nm,sources=recipe)
    by_site={(atom.residue.idx+1,atom.name):atom.idx for atom in native.atoms}
    if missing := identities.keys()-by_site.keys():
        raise ValueError(f"the Amber topology could not retain the deposited atom records {sorted(missing)}")
    xyz=ir.positions_angstrom
    mapped={by_site[key]:value for key,value in identities.items()}
    displacement=np.asarray([xyz[i]-row["position_angstrom"] for i,row in mapped.items()])
    offset=np.median(displacement,axis=0)
    error=float(np.max(np.linalg.norm(displacement-offset,axis=1)))
    if error>0.002:
        raise ValueError(f"the native c-heme model moved mapped atoms by {error:g} Å relative to each other")
    model_to_ir={row["model_atom_index"]:i for i,row in mapped.items()}
    graph={tuple(sorted((a.index,b.index))) for a,b in ir.topology.bonds()}
    harmonic={}
    for force in ir.system.getForces():
        if isinstance(force,mm.HarmonicBondForce):
            for i in range(force.getNumBonds()):
                first,second,length,k=force.getBondParameters(i)
                harmonic[tuple(sorted((first,second)))]=(length.value_in_unit(unit.angstrom),
                                                         k.value_in_unit(unit.kilocalorie_per_mole/unit.angstrom**2))
    exclusions=exception_parameters(ir.system)
    parameters=particle_parameters(ir.system)
    reports=[]
    axial=[]
    for site in report["sites"]:
        for record in site["connections"]:
            indices=tuple(sorted(model_to_ir[row["model_atom_index"]] for row in record["source"]))
            length,k=harmonic.get(indices,(0.,0.))
            exc=exclusions.get(indices)
            if indices not in graph or k<=0 or exc is None or abs(exc[0])>1e-10 or abs(exc[2])>1e-10:
                raise ValueError(f"the Amber model did not parameterize and exclude deposited edge {record}")
            reports.append({**record,"particles_zero_based":indices,"equilibrium_angstrom":length,
                            "curvature_kcal_mol_angstrom2":k,"nonbonded_exclusion":"zero Coulomb and LJ"})
            if record["kind"]=="axial_coordination":
                axial.append(indices)
    propionates=[r for r in ir.topology.residues() if r.name=="PRN"]
    for residue in propionates:
        sites=[atom for atom in residue.atoms() if atom.name in {"H11","H12","H21","H22"}]
        if len(sites)!=4 or any(abs(parameters[a.index][0])>1e-10 or abs(parameters[a.index][2])>1e-10 for a in sites):
            raise ValueError("the official PRN deprotonated dummy charges or LJ terms differ from their published values")
    contexts=list(ir.reference_types)
    for term in ir.structure.cmaps:
        for slot in range(1,6):
            atom=getattr(term,f"atom{slot}")
            contexts[atom.idx]=f"{atom.type}:{atom.residue.idx}"
    ir.structure=parmed_structure(ir.topology,ir.system,ir.positions,contexts,set())
    ir.native_amber=native
    ir.source_atoms=mapped
    ir.coordination_pairs=axial
    report.update({
        "native_templates":names,"solute_charge_e":charge,"native_topology_charge_e":ir.charge_e,
        "observed_atom_maximum_relative_displacement_angstrom":error,"solute_translation_angstrom":offset.tolist(),
        "validated_deposited_bonds":reports,"deprotonated_native_PRN_count":len(propionates),
        "PRN_dummy_particles":4*len(propionates),"known_nonzero_1_4_terms":sum(bool(q or eps) for q,_,eps in exclusions.values()),
        "source_atoms_retained":len(mapped),
    })
    ir.provenance={**ir.provenance,"source":report["source"],"source_sha256":report["source_sha256"],
                   "expected_charge_e":round(ir.charge_e),"explicit_gromacs_14":True,
                   "geometry_reference":"observed_atom_coordinates","native_c_type_heme":report}
    write_json(work/"c-heme-preparation.json",report)
    return ir
