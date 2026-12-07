#!/usr/bin/env python3

import json
import csv
import argparse
from pathlib import Path
import json
from collections import defaultdict

from Bio.PDB import PDBParser, PDBIO, Select, NeighborSearch
from Bio.Align import PairwiseAligner
from Bio.SeqUtils import seq1


# ============================================================
# Configuration
# ============================================================

INTERFACE_DISTANCE = 5.0  # Angstrom

# Residues classified as membrane should not be used
MEMBRANE_CLASSES = {
    "TM",
    "INTRAMEMBRANE",
}

# Topological compartments that are considered compatible
COMPATIBLE_COMPARTMENTS = {
    ("Cytoplasmic", "Cytoplasmic"),
    ("Cytoplasmic", "Cytosolic"),
    ("Cytosolic", "Cytoplasmic"),
    ("Cytosolic", "Cytosolic"),

    ("Extracellular", "Extracellular"),
    ("Extracellular", "Lumenal"),
    ("Lumenal", "Extracellular"),
    ("Lumenal", "Lumenal"),

    ("Nuclear", "Nuclear"),
}


# ============================================================
# Utilities
# ============================================================

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def normalize_sequence(seq):
    """
    Remove possible separators/null markers from the sequence JSON.
    """
    if seq is None:
        return ""

    seq = str(seq)

    # Your sequence JSON appears to contain <null_1> in some
    # pair entries. Remove it if present.
    seq = seq.replace("<null_1>", "")
    seq = seq.replace(" ", "")
    seq = seq.replace("\n", "")
    seq = seq.replace("\r", "")

    return seq.upper()


def residue_to_one_letter(residue):
    """
    Convert a PDB residue to one-letter amino-acid code.
    """
    resname = residue.get_resname().strip()

    try:
        aa = seq1(resname, custom_map={"MSE": "M"})
    except Exception:
        aa = "X"

    return aa


def get_chain_sequence(chain):
    """
    Extract the amino-acid sequence from residues actually present
    in the PDB chain.

    Returns:
        sequence
        residues
    """

    residues = []

    for residue in chain.get_residues():

        # Ignore hetero atoms / waters
        if residue.id[0] != " ":
            continue

        # Require at least one CA atom
        if "CA" not in residue:
            continue

        residues.append(residue)

    sequence = "".join(
        residue_to_one_letter(r)
        for r in residues
    )

    return sequence, residues


# ============================================================
# PDB → UniProt mapping
# ============================================================

def align_pdb_to_uniprot(pdb_sequence, uniprot_sequence):
    """
    Align PDB chain sequence against UniProt sequence.

    Returns a dictionary:

        PDB sequence index -> UniProt position

    Positions are 1-based.
    """

    aligner = PairwiseAligner()

    aligner.mode = "global"

    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -0.5

    alignments = aligner.align(
        pdb_sequence,
        uniprot_sequence
    )

    alignment = alignments[0]

    mapping = {}

    # Alignment coordinates
    pdb_blocks = alignment.aligned[0]
    uni_blocks = alignment.aligned[1]

    for pdb_block, uni_block in zip(pdb_blocks, uni_blocks):

        pdb_start, pdb_end = pdb_block
        uni_start, uni_end = uni_block

        length = min(
            pdb_end - pdb_start,
            uni_end - uni_start
        )

        for i in range(length):

            pdb_index = pdb_start + i
            uni_index = uni_start + i

            # sequence indices -> biological positions
            mapping[pdb_index] = uni_index + 1

    return mapping, alignment


# ============================================================
# Topology
# ============================================================

def classify_topology(uniprot_id, position, topology_db):
    """
    Return:

        TM
        INTRAMEMBRANE
        topological domain
        UNKNOWN
    """

    if uniprot_id.upper() not in topology_db:
        print(f"WARNING: {uniprot_id} not found in topology database")
        return "UNKNOWN"

    info = topology_db[uniprot_id]

    # --------------------------------------------------------
    # TM
    # --------------------------------------------------------

    for region in info.get("transmembrane", []):

        start = region["start"]
        end = region["end"]

        if start <= position <= end:
            return "TM"

    # --------------------------------------------------------
    # Intramembrane
    # --------------------------------------------------------

    for region in info.get("intramembrane", []):

        start = region["start"]
        end = region["end"]

        if start <= position <= end:
            return "INTRAMEMBRANE"

    # --------------------------------------------------------
    # Topological domains
    # --------------------------------------------------------

    for region in info.get("topological_domains", []):

        start = region["start"]
        end = region["end"]

        if start <= position <= end:
            return region["location"]

    return "UNKNOWN"


def topology_compatible(top_a, top_b):
    """
    Decide whether two residues can reasonably form a
    biologically meaningful protein-protein interface.
    """

    # Never keep membrane residues in the soluble/interface model
    if top_a in MEMBRANE_CLASSES:
        return False

    if top_b in MEMBRANE_CLASSES:
        return False

    # Unknown topology:
    # do NOT automatically reject it.
    #
    # This is important because your topology file contains
    # proteins with empty topological_domains.
    if top_a == "UNKNOWN" or top_b == "UNKNOWN":
        return True

    return (
        top_a,
        top_b
    ) in COMPATIBLE_COMPARTMENTS


# ============================================================
# Interface detection
# ============================================================

def find_interface_residues(chain_a, chain_b, cutoff=5.0):
    """
    Find residues in chain A and B having any heavy-atom
    contact <= cutoff Angstrom.

    Returns:

        interface_a
        interface_b

    where each contains PDB residue objects.
    """

    atoms_b = [
        atom
        for atom in chain_b.get_atoms()
        if atom.element != "H"
    ]

    ns = NeighborSearch(atoms_b)

    interface_a = set()
    interface_b = set()

    for atom_a in chain_a.get_atoms():

        if atom_a.element == "H":
            continue

        neighbors = ns.search(
            atom_a.coord,
            cutoff,
            level="R"
        )
        # print(f"Found {len(neighbors)} neighbors for atom {atom_a}")
        # print(f"Neighbors: {[residue_b for residue_b in neighbors]}")
        for residue_b in neighbors:

            if residue_b.id[0] != " ":
                continue

            if "CA" not in residue_b:
                continue

            residue_a = atom_a.get_parent()

            interface_a.add(residue_a)
            interface_b.add(residue_b)

    return interface_a, interface_b


# ============================================================
# Build residue information
# ============================================================

def make_residue_info(
    chain,
    uniprot_id,
    topology_db
):

    pdb_sequence, residues = get_chain_sequence(chain)

    return {
        id(residue): {
            "residue": residue,
            "pdb_chain": chain.id,
            "pdb_resnum": residue.id[1],
            "pdb_icode": residue.id[2].strip(),
            "aa": residue_to_one_letter(residue),
            "uniprot_id": uniprot_id,
            "sequence_index": i,
            "uniprot_position": None,
            "topology": "UNKNOWN",
        }
        for i, residue in enumerate(residues)
    }, pdb_sequence, residues


# ============================================================
# PDB filtering
# ============================================================

class ResidueSelect(Select):

    def __init__(self, keep_residues):
        self.keep_residues = keep_residues

    def accept_residue(self, residue):

        if id(residue) in self.keep_residues:
            return 1

        return 0


def write_filtered_pdb(structure, output_file, keep_residues):

    io = PDBIO()
    io.set_structure(structure)

    io.save(
        output_file,
        ResidueSelect(keep_residues)
    )

# ============================================================
# for calculating the average pLDDT and PAE for the interface residues in chain A and chain B
# ============================================================
#!/usr/bin/env python3
"""
Compute the average pLDDT across the heavy atoms (hydrogens excluded) of
two residue sets from an AlphaFold3-style `..._full_data_*.json` file and
its matching PDB.

"""

import json


# ----------------------------- PDB parsing ------------------------------ #

def is_hydrogen(atom_name: str, element: str) -> bool:
    if element:
        return element.strip().upper() == "H"
    name = atom_name.strip()
    if name.startswith("H"):
        return True
    if len(name) > 0 and name[0].isdigit() and len(name) > 1 and name[1] == "H":
        return True
    return False


def parse_pdb_atoms(pdb_path: str) -> list:
    """
    Return a list of dicts, one per ATOM record IN FILE ORDER (hydrogens
    included, flagged), each with chain, resnum, is_h.
    """
    atoms = []
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16]
            chain_id = line[21].strip()
            try:
                res_seq = int(line[22:26])
            except ValueError:
                continue
            element = line[76:78] if len(line) >= 78 else ""
            atoms.append(
                {
                    "chain": chain_id,
                    "resnum": res_seq,
                    "is_h": is_hydrogen(atom_name, element),
                }
            )
    return atoms


# ----------------------------- JSON parsing ------------------------------ #

def load_af3_data(json_path: str) -> dict:
    with open(json_path) as f:
        return json.load(f)


# ----------------------------- Core computation --------------------------- #

def average_atom_plddt(
    json_path: str,
    pdb_path: str,
    chain_a: str,
    residue_a: set,
    chain_b: str,
    residue_b: set,
):
    """
    Compute the average pLDDT over all heavy atoms belonging to residue_a
    (in chain_a) and residue_b (in chain_b), combined.

    Returns a dict with the combined average plus per-set breakdowns.
    """
    data = load_af3_data(json_path)
    atom_plddts = data["atom_plddts"]
    atom_chain_ids = data["atom_chain_ids"]
    pdb_atoms = parse_pdb_atoms(pdb_path)

    if len(pdb_atoms) != len(atom_plddts):
        raise ValueError(
            f"Atom count mismatch: PDB has {len(pdb_atoms)} ATOM records, "
            f"JSON has {len(atom_plddts)} atom_plddts entries. "
            "Positional atom<->residue mapping is not safe -- inspect files."
        )

    # Sanity check: chain sequence must match between PDB order and JSON order
    for i, (pa, jc) in enumerate(zip(pdb_atoms, atom_chain_ids)):
        if pa["chain"] != jc:
            raise ValueError(
                f"Chain mismatch at atom index {i}: PDB chain={pa['chain']!r} "
                f"vs JSON atom_chain_ids={jc!r}. Atom order between the PDB "
                "and JSON does not align -- positional mapping is not safe."
            )

    print(residue_a, residue_b)
    values_a, values_b = [], []

    for atom, plddt in zip(pdb_atoms, atom_plddts):
        if atom["is_h"]:
            continue
        # print(atom["chain"], atom["resnum"])
        if atom["chain"] == chain_a and atom["resnum"] in residue_a:
            values_a.append(plddt)
        elif atom["chain"] == chain_b and atom["resnum"] in residue_b:
            values_b.append(plddt)

    if not values_a and not values_b:
        raise ValueError(
            "No matching atoms found -- check chain ids / residue numbers "
            "against the PDB."
        )

    combined = values_a + values_b

    return {
        "combined_average_plddt": sum(combined) / len(combined),
        "n_atoms_combined": len(combined),
        "set_a_average_plddt": (sum(values_a) / len(values_a)) if values_a else None,
        "n_atoms_set_a": len(values_a),
        "set_b_average_plddt": (sum(values_b) / len(values_b)) if values_b else None,
        "n_atoms_set_b": len(values_b),
    }

#!/usr/bin/env python3
"""
Compute the average PAE (Predicted Aligned Error) between two sets of
residues, averaged at the RESIDUE level (i.e. the plain mean of
pae[i][j] over every residue_a x residue_b pair -- no atom-count
weighting).

"""

import json


def load_af3_data(json_path: str) -> dict:
    with open(json_path) as f:
        return json.load(f)


def build_token_index(data: dict) -> dict:
    """Return { (chain_id, res_id): token_index }."""
    return {
        (chain, res_id): i
        for i, (chain, res_id) in enumerate(
            zip(data["token_chain_ids"], data["token_res_ids"])
        )
    }


def average_residue_pae(
    json_path: str,
    chain_a: str,
    residue_a: list,
    chain_b: str,
    residue_b: list,
):
    """
    Compute the plain (unweighted) average PAE between residue_a (in
    chain_a) and residue_b (in chain_b).
    """
    data = load_af3_data(json_path)
    pae = data["pae"]
    token_index = build_token_index(data)

    values = []
    missing = []

    for ra in residue_a:
        tok_a = token_index.get((chain_a, ra))
        if tok_a is None:
            missing.append(f"{chain_a}{ra}")
            continue
        for rb in residue_b:
            tok_b = token_index.get((chain_b, rb))
            if tok_b is None:
                missing.append(f"{chain_b}{rb}")
                continue
            values.append(pae[tok_a][tok_b])

    if not values:
        raise ValueError(
            "No valid residue pairs found -- check chain ids / residue "
            f"numbers. Missing: {missing[:10]}"
        )

    return {
        "average_pae": sum(values) / len(values),
        "n_residue_pairs": len(values),
        "missing": sorted(set(missing)),
    }



# ============================================================
# Main processing
# ============================================================

def process_complex(
    pdb_file,
    topology_file,
    fasta_file,
    chain_map,
    output_prefix,
    af_full_info_file
):

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    topology_db = load_json(topology_file)
    fasta_db = load_json(fasta_file)
    af_full_info = load_json(af_full_info_file)

    for fields, data in af_full_info.items():
        print(f"AlphaFold full info: {fields} -> {len(data)} entries")


    fasta_db = {
        k: normalize_sequence(v)
        for k, v in fasta_db.items()
    }

    parser = PDBParser(
        QUIET=True
    )

    structure = parser.get_structure(
        "complex",
        pdb_file
    )

    model = next(structure.get_models())

    # --------------------------------------------------------
    # Validate chains
    # --------------------------------------------------------

    for chain_id, uniprot_id in chain_map.items():
        uniprot_id = uniprot_id.upper()
        if chain_id.upper() not in model:
            raise ValueError(
                f"Chain {chain_id} not found in PDB"
            )

        if uniprot_id.upper() not in fasta_db:
            raise ValueError(
                f"{uniprot_id} not found in FASTA JSON"
            )

        if uniprot_id.upper() not in topology_db:
            print(
                f"WARNING: {uniprot_id} not found "
                f"in topology JSON"
            )

    # --------------------------------------------------------
    # Map every chain to UniProt
    # --------------------------------------------------------

    residue_maps = {}

    for chain_id, uniprot_id in chain_map.items():
        uniprot_id = uniprot_id.upper()
        chain = model[chain_id]

        info, pdb_sequence, residues = make_residue_info(
            chain,
            uniprot_id,
            topology_db
        )

        uniprot_sequence = fasta_db[uniprot_id.upper()]

        mapping, alignment = align_pdb_to_uniprot(
            pdb_sequence,
            uniprot_sequence
        )

        print()
        print("=" * 70)
        print(f"CHAIN {chain_id} -> {uniprot_id}")
        print("=" * 70)

        print(
            f"PDB sequence length:     {len(pdb_sequence)}"
        )

        print(
            f"UniProt sequence length:  {len(uniprot_sequence)}"
        )

        print(
            f"Mapped residues:          {len(mapping)}"
        )

        # Attach UniProt position and topology
        for pdb_index, uni_position in mapping.items():

            residue = residues[pdb_index]

            info[id(residue)]["uniprot_position"] = uni_position

            info[id(residue)]["topology"] = classify_topology(
                uniprot_id,
                uni_position,
                topology_db
            )

        residue_maps[chain_id] = info

    # --------------------------------------------------------
    # Identify the two chains
    # --------------------------------------------------------

    if len(chain_map) != 2:

        raise ValueError(
            "This script currently expects exactly "
            "two protein chains."
        )

    chain_ids = list(chain_map.keys())

    chain_a_id = chain_ids[0]
    chain_b_id = chain_ids[1]

    chain_a = model[chain_a_id]
    chain_b = model[chain_b_id]

    # --------------------------------------------------------
    # Detect physical interface
    # --------------------------------------------------------

    interface_a, interface_b = find_interface_residues(
        chain_a,
        chain_b,
        cutoff=INTERFACE_DISTANCE
    )
    interfac_res_a = [residue.id[1] for residue in interface_a]
    interfac_res_b = [residue.id[1] for residue in interface_b]

    # calculate the average pLDDT and PAE for the interface residues in chain A and chain B
    avg_plddt_interface = average_atom_plddt(af_full_info_file, 
                                        pdb_file, 
                                        'A',
                                        interfac_res_a,
                                        'B',
                                        interfac_res_b)
    
    avg_pae_interface = average_residue_pae(af_full_info_file,
                                        'A',
                                        interfac_res_a,
                                        'B',
                                        interfac_res_b)
    print()
    print("=" * 70)
    for fields, data in avg_plddt_interface.items():
        print(f"Average pLDDT: {fields} -> {data}")
    for fields, data in avg_pae_interface.items():
        print(f"Average PAE: {fields} -> {data}")   

    print()
    print("=" * 70)
    print("PHYSICAL INTERFACE")
    print("=" * 70)

    print(
        f"{chain_a_id}: {len(interface_a)} residues"
    )

    print(
        f"{chain_b_id}: {len(interface_b)} residues"
    )

    # --------------------------------------------------------
    # Evaluate interface topology
    # --------------------------------------------------------

    rows = []

    keep_residues = set()

    # We only retain residues that participate in the interface
    # AND pass the topology filter.

    accepted_a = set()
    accepted_b = set()

    # --------------------------------------------------------
    # Pair residues physically
    # --------------------------------------------------------

    atoms_b = [
        atom
        for atom in chain_b.get_atoms()
        if atom.element != "H"
    ]

    ns_b = NeighborSearch(atoms_b)

    accepted_resid_a = set()
    accepted_resid_b = set()

    topology_compatible_pairs = []

    for residue_a in interface_a:
        info_a = residue_maps[chain_a_id][id(residue_a)]

        top_a = info_a["topology"]

        for atom_a in residue_a.get_atoms():

            if atom_a.element == "H":
                continue

            neighbors = ns_b.search(
                atom_a.coord,
                INTERFACE_DISTANCE,
                level="R"
            )

            for residue_b in neighbors:

                if residue_b.id[0] != " ":
                    continue

                if id(residue_b) not in residue_maps[chain_b_id]:
                    continue

                info_b = residue_maps[chain_b_id][id(residue_b)]

                top_b = info_b["topology"]

                distance = atom_a - min(
                    residue_b.get_atoms(),
                    key=lambda x: atom_a - x
                )

                compatible = topology_compatible(
                    top_a,
                    top_b
                )
                if not compatible:
                    print(
                        f"Topology incompatible: "
                        f"{chain_a_id} {info_a['pdb_resnum']} "
                        f"({top_a}) - "
                        f"{chain_b_id} {info_b['pdb_resnum']} "
                        f"({top_b})"
                    )
                else:
                    print(
                        f"Topology compatible: "
                        f"{chain_a_id} {info_a['pdb_resnum']} "
                        f"({top_a}) - "
                        f"{chain_b_id} {info_b['pdb_resnum']} "
                        f"({top_b})"
                    )

                topology_compatible_pairs.append(f"{chain_a_id} {info_a['pdb_resnum']} ({top_a}) - {chain_b_id} {info_b['pdb_resnum']} ({top_b})")

                rows.append({
                    "chain_a": chain_a_id,
                    "uniprot_a": chain_map[chain_a_id],
                    "pdb_residue_a": info_a["pdb_resnum"],
                    "uniprot_residue_a": info_a["uniprot_position"],
                    "aa_a": info_a["aa"],
                    "topology_a": top_a,

                    "chain_b": chain_b_id,
                    "uniprot_b": chain_map[chain_b_id],
                    "pdb_residue_b": info_b["pdb_resnum"],
                    "uniprot_residue_b": info_b["uniprot_position"],
                    "aa_b": info_b["aa"],
                    "topology_b": top_b,

                    "distance_A": round(distance, 3),

                    "topology_compatible":
                        compatible
                })

                if compatible:

                    accepted_a.add(
                        id(residue_a)
                    )
                    accepted_resid_a.add(residue_a.id[1])
                    accepted_resid_b.add(residue_b.id[1])

                    accepted_b.add(
                        id(residue_b)
                    )

    keep_residues.update(accepted_a)
    keep_residues.update(accepted_b)

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------
    # print(accepted_resid_a, accepted_resid_b)
    if not accepted_resid_a or not accepted_resid_b:
        print("No topology-compatible interface residues found.")
        accept_ave_plddt = {
            "combined_average_plddt": None,
            "n_atoms_combined": 0,
            "set_a_average_plddt": None,
            "n_atoms_set_a": 0,
            "set_b_average_plddt": None,
            "n_atoms_set_b": 0,
        }
        accept_ave_pae = {
            "average_pae": None,
            "n_residue_pairs": 0,
            "missing": [],
        }
    else:
        accept_ave_plddt = average_atom_plddt(af_full_info_file, pdb_file, 'A', accepted_resid_a, 'B', accepted_resid_b)
        accept_ave_pae = average_residue_pae(af_full_info_file, 'A', accepted_resid_a, 'B', accepted_resid_b)

    print()
    print("=" * 70)
    for fields, data in accept_ave_plddt.items():
        print(f"Average pLDDT (topology-compatible interface): {fields} -> {data}")
    for fields, data in accept_ave_pae.items():
        print(f"Average PAE (topology-compatible interface): {fields} -> {data}")

    print()
    print("=" * 70)
    print("TOPOLOGY FILTER")
    print("=" * 70)

    print(
        f"Accepted {chain_a_id}: "
        f"{len(accepted_a)} residues"
    )

    print(
        f"Accepted {chain_b_id}: "
        f"{len(accepted_b)} residues"
    )

    # --------------------------------------------------------
    # Output CSV
    # --------------------------------------------------------

    csv_file = f"{output_prefix}_interface.csv"

    fieldnames = [
        "chain_a",
        "uniprot_a",
        "pdb_residue_a",
        "uniprot_residue_a",
        "aa_a",
        "topology_a",

        "chain_b",
        "uniprot_b",
        "pdb_residue_b",
        "uniprot_residue_b",
        "aa_b",
        "topology_b",

        "distance_A",
        "topology_compatible",
    ]

    with open(csv_file, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    # --------------------------------------------------------
    # Output filtered PDB
    # --------------------------------------------------------

    filtered_pdb = (
        f"{output_prefix}_topology_filtered.pdb"
    )

    write_filtered_pdb(
        structure,
        filtered_pdb,
        keep_residues
    )

    # --------------------------------------------------------
    # Output report
    # --------------------------------------------------------

    report_file = f"{output_prefix}_report.txt"

    with open(report_file, "w") as f:

        f.write(
            "Topology-filtered protein-protein interface\n"
        )

        f.write("=" * 60 + "\n\n")

        f.write(
            f"PDB: {pdb_file}\n"
        )

        f.write(
            f"Interface cutoff: "
            f"{INTERFACE_DISTANCE} Å\n\n"
        )

        for chain_id, uniprot_id in chain_map.items():

            f.write(
                f"Chain {chain_id}: {uniprot_id}\n"
            )

        f.write("\n")

        f.write(
            f"Physical interface residues:\n"
        )

        f.write(
            f"  {chain_a_id}: {len(interface_a)}\n"
        )

        f.write(
            f"  {chain_b_id}: {len(interface_b)}\n\n"
        )

        f.write(
            f"Topology-compatible interface:\n"
        )

        f.write(
            f"  {chain_a_id}: {len(accepted_a)}\n"
        )

        f.write(
            f"  {chain_b_id}: {len(accepted_b)}\n"
        )

        f.write("Confidence metrics:\n")
        for fields, data in avg_plddt_interface.items():
            f.write(f"Average pLDDT: {fields} -> {data}\n")
        for fields, data in avg_pae_interface.items():
            f.write(f"Average PAE: {fields} -> {data}\n")

        for fields, data in accept_ave_plddt.items():
            f.write(f"Average pLDDT (topology-compatible interface): {fields} -> {data}\n")
        for fields, data in accept_ave_pae.items():
            f.write(f"Average PAE (topology-compatible interface): {fields} -> {data}\n")

        for line in topology_compatible_pairs:
            f.write(f"{line}\n") 
    print()
    print("=" * 70)
    print("OUTPUT")
    print("=" * 70)



    print(
        f"Interface CSV:       {csv_file}"
    )

    print(
        f"Filtered PDB:        {filtered_pdb}"
    )

    print(
        f"Report:              {report_file}"
    )


# ============================================================
# Command line
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pdb",
        required=True
    )

    parser.add_argument(
        "--topology",
        required=True
    )

    parser.add_argument(
        "--fasta",
        required=True
    )

    parser.add_argument(
        "--chain-a",
        required=True,
        help="PDB chain ID, e.g. A"
    )

    parser.add_argument(
        "--protein-a",
        required=True,
        help="UniProt ID, e.g. Q49AK4"
    )

    parser.add_argument(
        "--chain-b",
        required=True,
        help="PDB chain ID, e.g. B"
    )

    parser.add_argument(
        "--protein-b",
        required=True,
        help="UniProt ID, e.g. P62829"
    )

    parser.add_argument(
        "--output",
        default="filtered_complex"
    )

    parser.add_argument(
        "--af-full-info",
        required=True,
        help="Path to AlphaFold full information JSON file"
    )

    args = parser.parse_args()

    chain_map = {
        args.chain_a: args.protein_a,
        args.chain_b: args.protein_b
    }

    process_complex(
        pdb_file=args.pdb,
        topology_file=args.topology,
        fasta_file=args.fasta,
        chain_map=chain_map,
        output_prefix=args.output,
        af_full_info_file=args.af_full_info
    )


if __name__ == "__main__":
    main()