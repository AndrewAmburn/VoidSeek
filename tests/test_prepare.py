"""Preserve author residue numbering and reject ambiguous coordinate sets."""

from pathlib import Path
import unittest

import prepare

RAW = (Path(__file__).resolve().parents[1] / "examples" / "Q7WY78.pdb").read_text()
ATOMS = [line for line in RAW.splitlines() if line.startswith("ATOM  ")]


def shifted(chain):
    out = []
    for line in ATOMS:
        n = int(line[22:26])
        label = " 100A" if n == 2 else f"{n+99-int(n>2):4d} "
        out.append(line[:21] + chain + label + line[27:])
    return "\n".join(out) + "\n"


class Preparation(unittest.TestCase):
    def test_numbering(self):
        raw = shifted("B") + shifted(" ")
        self.assertEqual(prepare.chains(raw), {"B": 322, " ": 322})
        with self.assertRaisesRegex(ValueError, "Select one chain"):
            prepare.prepare(raw)
        for c in ["B", " "]:
            result = prepare.prepare(raw, c)
            self.assertEqual(result.numbers[:3], ["100", "100A", "101"])
            self.assertEqual(len(result.numbers), 322)
            restored = prepare.prepare(result.pdb)
            self.assertEqual(restored.numbers, list(map(str, range(1, 323))))
            self.assertEqual(restored.pdb, result.pdb)

    def test_no_inferred_continuity(self):
        bad = "\n".join(line for line in ATOMS if int(line[22:26]) not in range(7, 20))
        with self.assertRaisesRegex(ValueError, "backbone"):
            prepare.prepare(bad)
        with self.assertRaisesRegex(ValueError, "locations"):
            prepare.prepare(ATOMS[0][:16] + "B" + ATOMS[0][17:] + "\n" + RAW)
        with self.assertRaisesRegex(ValueError, "one MODEL"):
            prepare.prepare(RAW + RAW)
        with self.assertRaisesRegex(ValueError, "Missing Cα"):
            prepare.prepare(
                "\n".join(
                    line
                    for line in ATOMS
                    if not (line[12:16].strip() == "CA" and int(line[22:26]) == 3)
                )
            )
