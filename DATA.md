# Learning protein representations from negative space

## Supporting data and CPU inference

Extract the archive into an empty directory. Keep the weights next to the program in their original subdirectory. The tables include the initial comparison and follow-up experiments on the same panels. None of the commands contacts a server. No ligand, candidate site or trained language model is needed at prediction time.

### Reproduce the main estimates

Run `python3 reproduce.py` with a standard Python 3 installation. It checks the manifest and recomputes the original group and family comparisons from individual outcomes. Run `python analysis/check.py` with NumPy installed for the rank, bootstrap and placement checks. No training is required.

### Rank residues on a prepared chain

The CPU predictor requires Python 3, NumPy and SciPy. Use Python 3.12 and the dependency versions in requirements-replay.txt for figure reproduction. The files do not include an environment or installer. Run from the repository root. Choose a new output name for every run.

```
python3 voidseek.py examples/Q7WY78.pdb --out updated_example
python3 voidseek.py examples/Q7WY78.pdb --model static --out static_example
python3 voidseek.py examples/Q7WY78.pdb --model outward --out outward_example
```

Q7WY78 is a validation example, excluded from the reported test groups. The archived input had 322 residues. The default model placed 137 tokens, reported three centers and ranked Leu78 first. Coordinate versions and rounding can change predictions. Retrieve structures directly from the source databases under their own terms.

- Supply a single protein chain and model with one Cα per residue, 40–2,500 residues, continuous numbering from 1, no insertion codes and coordinates in Å. This is a parser limit. The demonstrated evaluation range is narrower.
- Resolve alternate conformations and remove extraneous chains before inference. Preserve a map to original residue identifiers if renumbering. The parser takes protein ATOM records, discards H and D, and retains occupancy at least 0.5 with blank, A or 1 alternate identifiers.
- AlphaFold confidence values must be present in the temperature-factor field on a scale from 0 to 100. For prepared experimental inputs add `--experimental` to set confidence to 90 throughout. Experimental B factors should never be interpreted as confidence.
- The nine models are independent four-fit ensembles. The default model uses updated cavity tokens. The static model uses the same positions but returns the initial wall encoding. The outward model uses Cα offsets, which can approach protein atoms. Six additional models pair returned states with probe centers, wall atoms or Cα atoms (see [README](README.md)). The weights correspond to the structure-only comparisons. External predictors and the contextual model are not bundled.
- The output folder contains `residues.csv` (rank, 1-based input position, amino acid and raw contact logit), `centers.csv` (up to three candidate centers, in rank order) and `positions.csv` (token or probe positions). XYZ coordinates retain the input frame. Logits are ranking scores and are not calibrated binding probabilities. Prediction does not establish ligand identity, affinity or allosteric function.

## Data dictionary

Tabulations use UTF-8 CSV. Empty cells mean that the measurement is unavailable or does not apply. Fractions and average precision (AP) are on a scale from 0 to 1. Identifiers are strings. The only bundled protein coordinates are the credited TagT demonstration file. No third-party model weights are included.

* `split.csv` contains the training, validation and original test accessions and connected-component assignments. Component identifiers have meaning within this analysis only. The validation panel was reused for model development.
* `proteins.csv` gives one row per evaluated chain. The key id corresponds to u in the other tables. Panel full is the original test panel. BioLiP uses PDB entry, chain and ligand identifiers. PocketWatch and full use UniProt accessions. Use unit to average AP within original test components before taking the mean over components. The two additional panels have one protein per sequence group. Compare only within a panel. Restricted = 1 defines the original subset retained after the joint training-inventory screen. On additional cohorts, extra_keep = 1 with extra_group defines the separate extended component exclusion. Length refers to the input chain. Model prefixes cavity, static and outward denote the three compact models above. Context denotes VoidSeek-Contextual, which uses ESM-2 and P2Rank. External columns use the primary chain input for each predictor. The suffixes ap, recall32 and hit3 indicate AP, fraction of all annotated contacts recovered within the first 32 ranks and any of the first three centers within 5 Å of the primary ligand centroid. No PocketWatch center endpoint was used.
* `factorial.csv` gives the four AP values for each input setting (arch), protein and evaluation group (cc). Cavity and outward identify sampling positions. Static and updated identify the state returned to residues. Feedback subtracts static from updated at a fixed position rule. Placement subtracts outward from cavity at fixed feedback. Interaction subtracts outward feedback from cavity feedback.
* `positions.csv` reports per-chain geometry and the frozen perturbation. Tokens and pool count used and available points. Probe_lt2 and token_lt2 give fractions within 2 Å of a protein heavy atom. Med_cavity and med_offset are median nearest-atom distances. Same_draw denotes the fraction selected identically and overlap_draw the fraction within 1.5 Å of an original point. For each remaining field, the base value uses the priority rule and the _draw suffix averages eight distance-matched samples. Mean_clearance and spacing are the mean distance to the nearest heavy atom and nearest other token, respectively. Enclosure is one minus the length of the mean unit vector to the 36 nearest atoms. Updated and static give contact AP. Coverage and center describe geometric coverage of BioLiP ligand atoms within 4 Å or their centroid within 5 Å, before applying any predicted displacement.
* `families.csv` uses one row per family with four structures. H0 defines the reference ligand and contacts. H1 is a separate ligand-bound input, and A1 and A2 are unbound inputs. The ligand is absent from model inputs. The fraction columns measure the fraction of aligned reference ligand heavy atoms within 2 Å of a protein atom. Subtract A1 from H1 for the principal contrast.

The [reference training code](TRAINING.md) accepts user-prepared labels. This archive omits upstream structures and labels for training and evaluation, apart from the demonstration input.

## Derived data for figures and diagnostics

* Figure 1 and the graphical abstract use `examples/Q7WY78.pdb` under its [original license](examples/README.md). The section passes through input token 56 and the Cα atoms of Val160 and Ile272.
* Figure 2 combines `factorial_summary.csv`, `depth_summary40.csv`, `geometry_summary45.csv` and `cross_summary42.csv`. Each contrast is paired on the same proteins. The legacy name "surface" in the factorial table means an outward offset. It has no clearance constraint.
* Figure 4 uses `profiles38.csv`, `exposure40.csv` and `exposure_summary40.csv`. Areas are in Å². The suffixes 120 and 480 specify surface sampling densities. Exposure is computed at annotated contacts for analysis only.
* Figure 3 uses `clark32.csv` for identifiers and AP, `atom_detail.csv` for aligned ligand overlap, and `state_comparisons.csv` and `atom_summary.csv` for reported intervals. H0 supplies the ligand, H1 a separate holo input and A1/A2 unbound inputs. Use family identifiers to join tables. The suffix 32 in file names labels the analysis version.
* Figure S1 uses the same identifiers and `case_distances.npz`. The keys combine family number with centered ligand coordinates or closest protein atom and token distances for each reference ligand atom, measured in Å. The figures do not require complete protein complexes. Figure S2 uses `examples38.csv`, one rank per annotated contact in the two selected chains.
* `profiles38.csv` contains evaluated length and contact count, reference-contact Cα packing within 10 Å, Cα to nearest token distance, fraction below confidence 70, mean confidence at contacts, enclosure, top-32 hit count, AP gain over static tokens, primary reference identifier and timing where available. Distances are in Å. The original dca3 field is a **binary** center endpoint. `trends38.csv` stores group-level Spearman coefficients, quartile summaries and adjusted slopes. `spacing38_detail.csv` and `spacing38_summary.csv` describe the four-draw spacing sensitivity. Initial and residual refer to the sorted nearest-neighbor distance discrepancy before and after swaps.
* `times38.csv` and `cold38.csv` report fresh CPU and H100 launches. `gpu38.csv` measures the loaded PyTorch runtime without output writing. `parity38.csv` checks numerical and rank agreement for three models, three GPU batch sizes and a Torch CPU path. `profile34.csv` gives per-chain CPU timings. Times are in seconds. z_seconds measures a different inference pipeline and excludes shared model startup.

### Source resources

Identifiers refer to [UniProt](https://www.uniprot.org/), [AlphaFold DB](https://alphafold.ebi.ac.uk/), [PDB](https://www.rcsb.org/), [BioLiP](https://zhanggroup.org/BioLiP/) and PocketWatch. Consult the original providers for structures and experimental annotations. The archived tables support reanalysis of the reported outcomes, not re-creation of the upstream databases. The repository includes no complete benchmark structures or label sets. The two case-study complexes are [3GP6](https://www.rcsb.org/structure/3GP6) and [7M96](https://www.rcsb.org/structure/7M96).

The files `times39.csv`, `cold39.csv`, `gpu39.csv` and `parity39.csv` repeat their 38 counterparts on the released source including input validation. They cover the same input chains, not a new evaluation cohort. GPU elapsed time excludes file output only in the gpu tables.

## Additional comparisons

Number suffixes identify the analysis that produced the file. IDs are `id` or `u`. In summary files, `n` is the number of resampling units, and `lo` and `hi` are the lower and upper percentiles of paired bootstrap estimates unless specified otherwise. Hold the panel, metric and sampling unit fixed. The original restricted subset is nested in the original test panel.

- `depth40.csv` and `validation40.csv` compare returned features with changes in residue attention. `blind40.csv` contains two summaries of the top 32 predictions computed without reference contacts. `depth_summary40.csv` summarizes paired contrasts. Only rows with `seed=mean` represent ensemble predictions. Individual fits are dependent measurements on the same proteins.
- `clearance38_detail.csv`, `shuffle41.csv`, `validation41.csv`, `sampling_summary41.csv`, `cross42.csv` and `cross_summary42.csv` record position perturbations and retraining. A draw is a repeat on one protein. Never count draws as additional proteins.
- `probe43.csv`, `anchor43.csv` and `alpha43.csv` give outcomes for the three alternative placements. Their `val43` counterparts contain development scores. `geometry_summary45.csv` includes AP, recall at 32 and the three-center hit rate where available. In the analysis scripts, `priority` is the default Delaunay placement and `full` in a model key means updated return. A gain is updated minus static. Subtracting two gains gives the difference in the return effect between locations.
- `paths45.csv` and `paths_summary45.csv` measure spatial coverage and additional possible residue neighbors via tokens. The Jaccard index is relative to the default cavity graph. These edges describe connectivity, independently of attention values.
- `ranks45.csv` contains the input hash, evaluated length, 1-based positive ranks, ends of tied score groups and available distances to the reference center in Å. The input coordinates are excluded. `precision45.csv` preserves both orderings of a near-tie for P40120 at ranks 245–246. Replaying the nine ensembles on 479 chains reproduces every top-32 recall and every available center hit. The one affected AP differs by less than 0.000015. The supplied summaries retain the archived evaluation.
- `contact46.csv` contains 642 proteins × 8 models × 5 records (four fits and the ensemble). Only residue labels contributed to training. `supervision_summary46.csv` reports the contact-only paired contrast, the original joint contrast and their difference (`interaction`). The `ilo` and `ihi` bounds refer to that difference. Minimum and maximum refer to the four seed-specific group means. No center metrics apply.
- `sources47.csv` and `sources48.csv` vary what residue information a token can read with the contact-only and joint objectives, respectively. The corresponding `sources_summary` files give paired AP and recall differences. The full model is a repeat of the original fit for that loss. The comparison called `prior` uses that earlier fit. These are controls on the same chains. See the [sender options](TRAINING.md#incoming-message-controls).

## Scaling and device checks

`scaling44.csv` lists the first 2,048 training chains in SHA-256 order using the string `size44/` followed by the accession. Only identifiers, lengths and file digests are provided. No outcome labels enter timing. `cpu44.csv` and `gpu44.csv` are the complete launches. `timing_summary46.csv` gives the median, range and throughput at each size. `top32_sha_match` compares the ordered ranking digest with the six-worker CPU result. Empty means that check does not apply. `parity46.csv` compares every structure on the largest workload. The `positions`, `cpu_ids` and `gpu_ids` fields are one-based, and `cpu_gap` is the largest CPU score gap among changed ranks. CPU ties can be resolved differently in CUDA.

Run `python analysis/timingSummary46.py data` to check the reported figures. To time the methods again, supply the identical prepared files named by accession and a P2Rank installation. Replace the manifest with your own if the coordinates differ. Each run checks the input hashes before timing.

```bash
python benchmarks/scale.py inputs data/scaling44.csv --prank /path/to/prank --out cpu.csv
python benchmarks/scale.py inputs data/scaling44.csv --device cuda --workers 6 --out gpu.csv
python benchmarks/parity.py inputs data/scaling44.csv --out parity.csv
```
