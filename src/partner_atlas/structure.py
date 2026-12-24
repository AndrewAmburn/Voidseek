"""Prepare isolated protein chains without using partner coordinates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np

AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYVX"
_MIN_RESIDUES = 10
_MIN_ATOMS = 25


@dataclass(frozen=True, slots=True, eq=False)
class Chain:
    """One receptor chain, its full sequence and the observed heavy atoms.

    `positions` are one-based offsets into `sequence`. Author numbers and
    insertion codes are kept separately so missing residues are never scored.
    When only observed residues are available, `label_positions` retains
    any deposited mmCIF indices separately from the compact sequence offsets.
    `parents` maps each atom to a zero-based row in the observed residue list.
    """

    id: str
    sequence: str
    positions: np.ndarray
    numbers: tuple[int, ...]
    insertions: tuple[str, ...]
    residues: str
    xyz: np.ndarray
    elements: np.ndarray
    names: np.ndarray
    parents: np.ndarray
    has_full_sequence: bool
    label_positions: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.positions)

    @property
    def polymer_positions(self) -> np.ndarray:
        """Positions for topology and output, preserving deposited polymer gaps."""
        return self.positions if self.label_positions is None else self.label_positions

    @property
    def ca(self) -> np.ndarray:
        """Observed alpha-carbon coordinates in polymer order (ångströms)."""
        return self.xyz[self.names == b"CA"]

    @property
    def input_warnings(self) -> list[str]:
        """Describe gaps in the sequence or coordinates used for scoring."""
        notes = []
        if not self.has_full_sequence:
            notes.append("Polymer sequence unavailable. ESM-2 used the observed residues only.")
            if self.label_positions is not None and not np.array_equal(
                self.label_positions, self.positions
            ):
                notes.append("Reported positions retain the deposited mmCIF numbering and gaps.")
        elif len(self.sequence) != len(self):
            notes.append("ESM-2 used the polymer sequence. Only observed residues are scored.")
        if len(self.xyz) == len(self):
            notes.append(
                "Only Cα atoms are present. The model relies on side chains and backbone "
                "geometry. Use a structure with complete heavy atoms for reliable ranking."
            )
        else:
            complete = (
                np.bincount(self.parents[np.isin(self.names, [b"N", b"C"])], minlength=len(self))
                == 2
            )
            if not complete.all():
                notes.append(
                    f"Backbone N or C atoms are missing at {int((~complete).sum())} of "
                    f"{len(self)} observed residues. Local geometry there is approximate."
                )
            # Check the atoms that actually survived occupancy and conformer
            # selection. OXT is a separate terminal atom, not a replacement for O.
            missing_o = np.bincount(self.parents[self.names == b"O"], minlength=len(self)) == 0
            if missing_o.any():
                notes.append(
                    f"Backbone O is missing at {int(missing_o.sum())} of {len(self)} observed "
                    "residues. Check the oxygen coordinates and atom names."
                )
            # Glycine has no Cβ. For unknown residues we cannot assume one.
            expect_cb = np.fromiter((aa not in "GX" for aa in self.residues), dtype=bool)
            missing_cb = expect_cb & (
                np.bincount(self.parents[self.names == b"CB"], minlength=len(self)) == 0
            )
            if missing_cb.any():
                notes.append(
                    f"Cβ is missing at {int(missing_cb.sum())} of {int(expect_cb.sum())} "
                    "residues expected to have one. Side-chain contacts there may be less reliable."
                )
        return notes


def _letter(name: str) -> str:
    # Gemmi uses lowercase for the parent amino acid of a modification.
    return gemmi.find_tabulated_residue(name).one_letter_code.strip().upper() or "X"


def _atoms(residue: gemmi.Residue) -> dict[str, gemmi.Atom]:
    """Choose a single conformer by mean occupancy, retaining shared atoms."""
    candidates = [a for a in residue if a.occ > 0 and not a.is_hydrogen()]
    occupancies: dict[str, list[float]] = defaultdict(list)
    for atom in candidates:
        if atom.has_altloc():
            occupancies[atom.altloc].append(atom.occ)
    chosen = min(
        occupancies, key=lambda k: (-sum(occupancies[k]) / len(occupancies[k]), k), default=None
    )
    selected = [a for a in candidates if not a.has_altloc() or a.altloc == chosen]
    # Reused author IDs can cause Gemmi to merge same-name residues. A dict
    # would silently pair the last Cα with the first residue's sequence label.
    if sum(a.name == "CA" and a.element.name == "C" for a in selected) > 1:
        raise ValueError(f"Duplicate Cα atoms at residue {residue.seqid}. Check author IDs.")
    return {a.name: a for a in selected}


def _canonical_sequences(doc: gemmi.cif.Document) -> dict[str, str]:
    """Read deposited parent sequences, including modified polymer residues."""
    if not len(doc):
        return {}
    rows = doc[0].find("_entity_poly.", ["entity_id", "pdbx_seq_one_letter_code_can"])
    sequences = {}
    for row in rows:
        sequence = "".join(gemmi.cif.as_string(row[1]).split()).upper()
        if sequence and sequence.isascii() and sequence.isalpha():
            sequences[gemmi.cif.as_string(row[0])] = sequence
    return sequences


def _assign_sequence_positions(structure: gemmi.Structure) -> None:
    """Infer labels only for polymers without any deposited positions."""
    saved = []
    if structure.input_format == gemmi.CoorFormat.Mmcif:
        for chain in structure[0]:
            # Gemmi can realign an entire polymer if just an end label is
            # missing. Preserve all its original labels, including missing
            # ones, so a partial mapping cannot appear complete downstream.
            labeled = {r.subchain for r in chain if r.label_seq is not None}
            saved.extend((r, r.label_seq) for r in chain if r.subchain in labeled)
    structure.assign_label_seq_id()
    for residue, label in saved:
        residue.label_seq = label


@dataclass(frozen=True, slots=True)
class _PreviewTrace:
    """A short polymer for display only. No sequence or model inputs."""

    id: str
    points: list[list[float]]
    atoms: int


def _read_chain(
    chain: gemmi.Chain,
    entities: dict[str, gemmi.Entity],
    sequences: dict[str, str],
    short: list[_PreviewTrace] | None = None,
) -> Chain | None:
    parts = defaultdict(list)
    for residue in chain:
        if residue.entity_type != gemmi.EntityType.Polymer:
            continue
        info = gemmi.find_tabulated_residue(residue.name)
        if not info.is_amino_acid() and residue.het_flag == "H":
            # An unfamiliar HETATM can still be part of a declared polypeptide.
            entity = entities.get(residue.subchain)
            if (
                entity is None
                or entity.polymer_type
                not in (gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD)
                or residue.label_seq is None
            ):
                continue
        atoms = _atoms(residue)
        if "CA" in atoms and atoms["CA"].element.name == "C":
            parts[residue.subchain].append((residue, atoms))
    if not parts:
        return None
    if len(parts) > 1:
        raise ValueError(
            f"Chain {chain.name!r} contains multiple protein polymers. Supply them separately."
        )
    subchain, observed = next(iter(parts.items()))
    count = sum(len(atoms) for _, atoms in observed)
    if len(observed) < _MIN_RESIDUES or count < _MIN_ATOMS:
        if short is not None:
            points = []
            for idx, (res, atoms) in enumerate(observed, 1):
                ca = atoms["CA"].pos
                position = res.label_seq if res.label_seq is not None else idx
                if not np.isfinite((ca.x, ca.y, ca.z)).all():
                    raise ValueError(f"Nonfinite coordinates in chain {chain.name!r}.")
                points.append([int(position), ca.x, ca.y, ca.z])
            short.append(_PreviewTrace(chain.name, points, count))
        return None

    entity = entities.get(subchain)
    sequence = (
        "".join(_letter(name.split(",")[0]) for name in entity.full_sequence) if entity else ""
    )
    if entity and entity.name in sequences:
        declared = sequences[entity.name]
        if sequence and len(sequence) != len(declared):
            raise ValueError(f"Conflicting polymer sequence lengths in chain {chain.name!r}.")
        sequence = declared
    has_full_sequence = bool(sequence)
    label_positions = None
    if sequence or any(res.label_seq is not None for res, _ in observed):
        if any(res.label_seq is None for res, _ in observed):
            raise ValueError(
                f"Could not map every observed residue in chain {chain.name!r} to its sequence. "
                "Check for missing label_seq_id values."
            )
        observed.sort(key=lambda row: row[0].label_seq)
        positions = np.asarray([res.label_seq for res, _ in observed], dtype=np.int32)
        if (
            positions[0] < 1
            or (sequence and positions[-1] > len(sequence))
            or np.any(np.diff(positions) <= 0)
        ):
            raise ValueError(
                f"Duplicate or out-of-range sequence positions in chain {chain.name!r}."
            )
        if not sequence:
            label_positions = positions
    else:
        # Alternative residue identities can be separate Gemmi residues at
        # one author site. Never turn them into successive ESM-2 tokens.
        sites = {(res.seqid.num, res.seqid.icode.strip()) for res, _ in observed}
        if len(sites) != len(observed):
            raise ValueError(
                f"Duplicate author residue number and insertion code in chain {chain.name!r}. "
                "Resolve alternate residue identities or supply explicit sequence positions."
            )
    if not sequence:
        sequence = "".join(_letter(res.name) for res, _ in observed)
        positions = np.arange(1, len(observed) + 1, dtype=np.int32)

    names, elements, xyz, parents = [], [], [], []
    numbers, insertions, letters = [], [], []
    for i, (residue, atoms) in enumerate(observed):
        code = _letter(residue.name)
        known = sequence[positions[i] - 1]
        if code == "X" or code not in AMINO_ACIDS:
            code = known
        elif known not in ("X", code) and gemmi.find_tabulated_residue(residue.name).is_standard():
            raise ValueError(
                f"Sequence mismatch in chain {chain.name!r} at residue {residue.seqid}."
            )
        letters.append(code if code in AMINO_ACIDS else "X")
        numbers.append(residue.seqid.num)
        insertions.append(residue.seqid.icode.strip())
        for atom in atoms.values():
            names.append(atom.name)
            elements.append(atom.element.atomic_number)
            parents.append(i)
            xyz.append((atom.pos.x, atom.pos.y, atom.pos.z))
    coords = np.asarray(xyz, dtype=np.float32)
    if not np.isfinite(coords).all():
        raise ValueError(f"Nonfinite coordinates in chain {chain.name!r}.")
    return Chain(
        id=chain.name,
        sequence=sequence,
        positions=positions,
        numbers=tuple(numbers),
        insertions=tuple(insertions),
        residues="".join(letters),
        xyz=coords,
        elements=np.asarray(elements, dtype=np.uint8),
        names=np.asarray(names, dtype="S5"),
        parents=np.asarray(parents, dtype=np.int32),
        has_full_sequence=has_full_sequence,
        label_positions=label_positions,
    )


def read_chains(path: str | Path, chain: str | None = None) -> list[Chain]:
    """Read independently scored protein chains from model 1 of a PDB or mmCIF.

    Select by author chain ID. Non-polymers, waters, hydrogen atoms and
    zero-occupancy atoms are discarded. If polymer sequence metadata are
    absent, only observed residues with a carbon Cα enter the sequence.
    """
    return _load_chains(path, chain)


def _load_chains(
    path: str | Path,
    chain: str | None = None,
    *,
    short: list[_PreviewTrace] | None = None,
) -> list[Chain]:
    with Path(path).open("rb") as stream:
        prefix = stream.read(4096)
    if not prefix or b"\x00" in prefix or prefix.startswith(b"\x1f\x8b"):
        raise ValueError("Expected an uncompressed PDB or mmCIF text file.")
    try:
        # Detect the format from file contents so extensionless uploads also work.
        doc = gemmi.cif.Document()
        structure = gemmi.read_structure(str(path), format=gemmi.CoorFormat.Detect, save_doc=doc)
        sequences = _canonical_sequences(doc)
        if structure.input_format not in (gemmi.CoorFormat.Pdb, gemmi.CoorFormat.Mmcif):
            raise ValueError("Unsupported coordinate format")
        if not len(structure):
            raise ValueError("No models")
        structure.setup_entities()
        _assign_sequence_positions(structure)
    except (ValueError, RuntimeError, IndexError) as exc:
        raise ValueError("Could not parse the structure as PDB or mmCIF.") from exc

    entities = {s: entity for entity in structure.entities for s in entity.subchains}
    chains = []
    for raw in structure[0]:
        if chain is not None and raw.name != chain:
            continue
        receptor = _read_chain(raw, entities, sequences, short)
        if receptor is not None:
            chains.append(receptor)
    if not chains:
        scope = f" in chain {chain!r}" if chain is not None else ""
        raise ValueError(
            f"No eligible protein{scope}. Each chain needs at least {_MIN_RESIDUES} residues "
            f"with a Cα and {_MIN_ATOMS} heavy atoms."
        )
    return chains
