"""Select one continuous chain and keep its PDB residue identifiers.

This utility handles numbering, not structural repair. It does not resolve
alternate conformers, model missing loops, or combine biological assemblies.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import math
import string

VALID = " " + string.ascii_letters + string.digits


@dataclass
class Chain:
    name: str
    numbers: list
    pdb: str


def chains(raw):
    """Return PDB identifiers with ATOM C-alpha entries, in file order."""
    records = raw.splitlines()
    if sum(line.startswith("MODEL ") for line in records) > 1:
        raise ValueError("Extract one MODEL before importing.")
    found = {}
    for line in records:
        if not line.startswith("ATOM  "):
            continue
        if len(line) < 66:
            raise ValueError("Truncated PDB ATOM record.")
        if line[21] not in VALID:
            raise ValueError("Use a single alphanumeric chain ID or a blank.")
        if line[12:16].strip() == "CA":
            found.setdefault(line[21], set()).add(line[22:27])
    if not found:
        raise ValueError("Expected PDB ATOM records with Cα coordinates.")
    return {key: len(ids) for key, ids in found.items()}


def prepare(raw, name=None):
    """Reindex one chain. Reject breaks rather than bridging missing residues."""
    choices = chains(raw)
    if name is None:
        if len(choices) != 1:
            raise ValueError("Select one chain from " + ", ".join(repr(k) for k in choices))
        name = next(iter(choices))
    if name not in choices:
        raise ValueError("Chain not present in this PDB file.")
    numbers, output, seen = [], [], set()
    ca = []
    ended = False
    last = None
    residue_type = None
    for line in raw.splitlines():
        if line.startswith("TER") and numbers and line[21:22] in ("", name):
            ended = True
        if not line.startswith("ATOM  ") or line[21] != name:
            continue
        if ended:
            raise ValueError("Two segments have the same chain ID. Extract one segment.")
        element = line[76:78].strip().upper()
        if element in {"H", "D"}:
            continue
        if element not in {"C", "N", "S", "O", "P", "SE"}:
            raise ValueError("Check protein elements in PDB columns 77 and 78.")
        if line[16] != " ":
            raise ValueError("Resolve alternate locations before importing.")
        if line[26] not in " " + string.ascii_letters:
            raise ValueError("Unexpected PDB insertion code.")
        key = str(int(line[22:26])) + line[26].strip()
        if key != last:
            if key in seen:
                raise ValueError("Residue blocks must be contiguous and unique.")
            if len(numbers) >= 2500:
                raise ValueError("Choose a chain with 40–2,500 residues.")
            numbers.append(key)
            seen.add(key)
            ca.append(None)
            last = key
            residue_type = line[17:20]
        if line[17:20] != residue_type:
            raise ValueError(f"Multiple residue types at {key}.")
        if not float(line[54:60]) >= 0.5:
            continue
        if line[12:16].strip() == "CA":
            if ca[-1] is not None:
                raise ValueError(f"Multiple Cα positions at {key}.")
            ca[-1] = tuple(float(line[j : j + 8]) for j in (30, 38, 46))
        output.append(line[:22] + f"{len(numbers):4d} " + line[27:])
    if len(numbers) < 40:
        raise ValueError("Choose a chain with 40–2,500 residues.")
    for i, point in enumerate(ca):
        if point is None:
            raise ValueError(f"Missing Cα at {numbers[i]} with occupancy ≥0.5.")
        if i and not 2.5 <= math.dist(ca[i - 1], point) <= 4.5:
            raise ValueError(
                f"Check the backbone between {numbers[i-1]} and {numbers[i]}. "
                "Choose one continuous chain."
            )
    return Chain(name, numbers, "\n".join(output) + "\nEND\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdb", type=Path)
    parser.add_argument("--chain", help="PDB chain identifier. Use _ for a blank.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    name = " " if args.chain == "_" else args.chain
    try:
        chain = prepare(args.pdb.read_text(), name)
        from voidseek import featurize

        featurize(chain.pdb, experimental=True)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "chain.pdb").write_text(chain.pdb)
    with (args.out / "residues.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "chain", "pdb_residue"])
        for i, number in enumerate(chain.numbers, 1):
            writer.writerow([i, chain.name, number])


if __name__ == "__main__":
    main()
