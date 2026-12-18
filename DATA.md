# Learning protein representations from negative space

## Supporting data and CPU inference

Extract the archive into an empty directory. Keep the weights next to the program in their original subdirectory. All files refer to the same frozen comparison. None of the commands contacts a server. No ligand, candidate site or trained language model is needed at prediction time.

### Reproduce the main estimates

Run `python3 reproduce.py` with a standard Python 3 installation. It checks the manifest and recomputes the group-weighted means and paired differences for the two main tables and Figures 2 and 3. It operates on the supplied per-protein outcomes. It does not repeat training or calculate uncertainty intervals. The manuscript and Supporting Information specify the paired bootstrap and selection procedures.

### Rank residues on a prepared chain

The CPU predictor requires Python 3, NumPy and SciPy. It was checked with Python 3.8.8, NumPy 1.22.4 and SciPy 1.6.2. The files do not include an environment or installer. Run from the repository root. Choose a new output name for every run.

```
python3 voidseek.py examples/Q7WY78.pdb --out updated_example
python3 voidseek.py examples/Q7WY78.pdb --model static --out static_example
python3 voidseek.py examples/Q7WY78.pdb --model outward --out outward_example
```

Q7WY78 is a validation example, excluded from the reported test groups. The archived input had 322 residues. The default model placed 137 tokens, reported three centers and ranked Leu78 first. Coordinate versions and rounding can change predictions. Retrieve structures directly from the source databases under their own terms.

- Supply a single protein chain and model with one Cα per residue, 40–2,500 residues, continuous numbering from 1, no insertion codes and coordinates in Å. This is a parser limit. The demonstrated evaluation range is narrower.
- Resolve alternate conformations and remove extraneous chains before inference. Preserve a map to original residue identifiers if renumbering. The parser takes protein ATOM records, discards H and D, and retains occupancy at least 0.5 with blank, A or 1 alternate identifiers.
- AlphaFold confidence values must be present in the temperature-factor field on a scale from 0 to 100. For prepared experimental inputs add `--experimental` to set confidence to 90 throughout. Experimental B factors should never be interpreted as confidence.
- The three models are independent four-fit ensembles. The default model uses updated cavity tokens. The static model uses the same positions but returns the initial wall encoding. The outward model uses Cα offsets, which can approach protein atoms. The weights correspond to the structure-only comparisons. External predictors and the contextual model are not bundled.
- The output folder contains `residues.csv` (rank, 1-based input position, amino acid and raw contact logit), `centers.csv` (up to three candidate centers, in rank order) and `positions.csv` (token or probe positions). XYZ coordinates retain the input frame. Logits are ranking scores and are not calibrated binding probabilities. Prediction does not establish ligand identity, affinity or allosteric function.

## Data dictionary

Tabulations use UTF-8 CSV. Empty cells mean that the measurement is unavailable or does not apply. Fractions and average precision (AP) are on a scale from 0 to 1. Identifiers are strings. The only bundled protein coordinates are the credited TagT demonstration file. No third-party model weights are included.

* `split.csv` contains the training, validation and original test accessions and connected-component assignments. Component identifiers have meaning within this analysis only. The validation panel was reused for model development.
* `proteins.csv` gives one row per evaluated chain. The key id corresponds to u in the other tables. Panel full is the original test panel. BioLiP uses PDB entry, chain and ligand identifiers. PocketWatch and full use UniProt accessions. Use unit to average AP within original test components before taking the mean over components. The two additional panels have one protein per sequence group. Compare only within a panel. Restricted = 1 defines the original subset retained after the joint training-inventory screen. On additional cohorts, extra_keep = 1 with extra_group defines the separate extended component exclusion. Length refers to the input chain. Model prefixes cavity, static and outward denote the three compact models above. Context denotes VoidSeek-Contextual, which uses ESM-2 and P2Rank. External columns use the primary chain input for each predictor. The suffixes ap, recall32 and hit3 indicate AP, fraction of contacts among the first 32 ranks and any of the first three centers within 5 Å of the primary ligand centroid. No PocketWatch center endpoint was used.
* `factorial.csv` gives the four AP values for each input setting (arch), protein and evaluation group (cc). Cavity and outward identify sampling positions. Static and updated identify the state returned to residues. Feedback subtracts static from updated at a fixed position rule. Placement subtracts outward from cavity at fixed feedback. Interaction subtracts outward feedback from cavity feedback.
* `positions.csv` reports per-chain geometry and the frozen perturbation. Tokens and pool count used and available points. Probe_lt2 and token_lt2 give fractions within 2 Å of a protein heavy atom. Med_cavity and med_offset are median nearest-atom distances. Same_draw denotes the fraction selected identically and overlap_draw the fraction within 1.5 Å of an original point. For each remaining field, the base value uses the priority rule and the _draw suffix averages eight distance-matched samples. Mean_clearance and spacing are the mean distance to the nearest heavy atom and nearest other token, respectively. Enclosure is one minus the length of the mean unit vector to the 36 nearest atoms. Updated and static give contact AP. Coverage and center describe geometric coverage of BioLiP ligand atoms within 4 Å or their centroid within 5 Å, before applying any predicted displacement.
* `families.csv` uses one row per family with four structures. H0 defines the reference ligand and contacts. H1 is a separate ligand-bound input, and A1 and A2 are unbound inputs. The ligand is absent from model inputs. The fraction columns measure the fraction of aligned reference ligand heavy atoms within 2 Å of a protein atom. Subtract A1 from H1 for the principal contrast.

The CPU implementation and score tables support inspection of the main comparisons. They do not provide the full training pipeline, all upstream labels or all source files used for the supplementary experiments.

## Derived data for figures and diagnostics

* Figure 1 and the graphical abstract use `examples/Q7WY78.pdb` under its [original license](examples/README.md). The section passes through input token 56 and the Cα atoms of Val160 and Ile272.
* Figure 2 uses `factorial_summary.csv` for paired means and reported bootstrap bounds. The paired data are in `factorial.csv`. The upstream summary labels the outward-offset condition "surface". These probes are not constrained to the solvent-accessible surface.
* Figure 3 uses `clark32.csv` for identifiers and AP, `atom_detail.csv` for aligned ligand overlap, and `state_comparisons.csv` and `atom_summary.csv` for reported intervals. H0 supplies the ligand, H1 a separate holo input and A1/A2 unbound inputs. Use family identifiers to join tables. The suffix 32 in file names labels the analysis version.
* Figure S1 uses the same identifiers and `case_distances.npz`. The keys combine family number with centered ligand coordinates or closest protein atom and token distances for each reference ligand atom, measured in Å. The figures do not require complete protein complexes. Figure S2 uses `examples38.csv`, one rank per annotated contact in the two selected chains.
* `profiles38.csv` contains evaluated length and contact count, reference-contact Cα packing within 10 Å, Cα to nearest token distance, fraction below confidence 70, mean confidence at contacts, enclosure, top-32 hit count, AP gain over static tokens, primary reference identifier and timing where available. Distances are in Å. The original dca3 field is a **binary** center endpoint. `trends38.csv` stores group-level Spearman coefficients, quartile summaries and adjusted slopes. `spacing38_detail.csv` and `spacing38_summary.csv` describe the four-draw spacing sensitivity. Initial and residual refer to the sorted nearest-neighbor distance discrepancy before and after swaps.
* `times38.csv` and `cold38.csv` report fresh CPU and H100 launches. `gpu38.csv` measures the loaded PyTorch runtime without output writing. `parity38.csv` checks numerical and rank agreement for three models, three GPU batch sizes and a Torch CPU path. `profile34.csv` gives per-chain CPU timings. Times are in seconds. z_seconds measures a different inference pipeline and excludes shared model startup.

### Source resources

Identifiers refer to [UniProt](https://www.uniprot.org/), [AlphaFold DB](https://alphafold.ebi.ac.uk/), [PDB](https://www.rcsb.org/), [BioLiP](https://zhanggroup.org/BioLiP/) and PocketWatch. Consult the original providers for structures and experimental annotations. The archived tables support reanalysis of the reported outcomes, not re-creation of the upstream databases. The repository includes no complete benchmark structures or label sets. The two case-study complexes are [3GP6](https://www.rcsb.org/structure/3GP6) and [7M96](https://www.rcsb.org/structure/7M96).

The files `times39.csv`, `cold39.csv`, `gpu39.csv` and `parity39.csv` repeat their 38 counterparts on the released source including input validation. They cover the same input chains, not a new evaluation cohort. GPU elapsed time excludes file output only in the gpu tables.
