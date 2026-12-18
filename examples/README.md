# Worked example

Q7WY78 is a validation chain (TagT), not a held-out performance example.
The unmodified model comes from [AlphaFold DB](https://alphafold.ebi.ac.uk/entry/Q7WY78),
Google DeepMind and EMBL-EBI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
It retains its source license. See Jumper et al. (2021), doi:10.1038/s41586-021-03819-2,
and Varadi et al. (2024), doi:10.1093/nar/gkad1011.

Run from the repository root. Choose a new output directory.

    python voidseek.py examples/Q7WY78.pdb --out outputs/example

The updated model places 137 tokens, ranks 322 residues and returns three centers.
Leu78, Leu235 and Val160 lead the ranking. Compare with expected/residues.csv,
expected/positions.csv and expected/centers.csv allowing for floating-point rounding.
These files contain predictions, not reference labels.
