# Fit a structure-only ensemble

Use [the main guide](README.md) for pretrained inference. This guide covers training on your own labeled structures. A training run requires both structure files and experimentally derived ligand labels. The public evaluation tables contain summaries and cannot be used as labels for fitting. No external prediction service is called.

## 1. Make a split before training

Create a CSV with these columns. Paths are relative to the manifest. The two rows below only illustrate the schema.

```csv
id,group,split,source,pdb,labels
protein_1,family_1,train,predicted,inputs/one.pdb,labels/one.npz
protein_2,family_2,validation,experimental,inputs/two.pdb,labels/two.npz
```

Assign entire related groups to one partition. For the research evaluation we connected structures by DIAMOND, Foldseek and shared experimental depositions. Supply those groups yourself. The loader rejects repeated IDs, shared groups and exact sequences across partitions. It cannot infer remote homologs. Keep test rows out of this CSV.

Use prepared single-chain PDBs numbered 1 through N. The source field selects pLDDT from the B-factor column for predicted structures or constant confidence for experimental structures. Remove bound compounds from inputs. If you extract a chain or align a reference ligand, apply the corresponding index and coordinate transformations to its labels.

## 2. Supply a label archive per protein

Store each array with NumPy, without object types or pickle. All coordinates must already be in the input protein's frame in ångströms. These arrays supervise training. They are never node inputs.

| Name | Shape | Meaning |
| --- | --- | --- |
| `sequence` | scalar Unicode | Exact one-letter sequence of the prepared protein |
| `contact` | N | Binary union of the observed ligand contacts |
| `known` | N | Binary mask for positions eligible for the contact loss and validation AP |
| `centers` | sites × 3 | Reference ligand centers |
| `ligand_atoms` | atoms × 3 | All selected ligand heavy atoms |

For example, with arrays prepared from your own reference data, use

```python
import numpy as np

np.savez_compressed(
    "labels/one.npz",
    sequence=np.asarray(sequence),
    contact=np.asarray(contact, dtype=np.uint8),
    known=np.asarray(known, dtype=np.uint8),
    centers=np.asarray(centers, dtype=np.float32),
    ligand_atoms=np.asarray(ligand_atoms, dtype=np.float32),
)
```

The study used a 4.5 Å heavy-atom contact cutoff in the experimental complex. Derive contact identities before transforming ligand coordinates into the prediction frame. Never treat a missing residue as a measured negative. Include at least one known contact per protein. The code validates alignment to the input sequence and array shapes. Check atom and site definitions in your own data separately.

## 3. Fit and reload

In the environment from the quick start, install [PyTorch](https://pytorch.org/get-started/locally/). Choose a **new** output directory for each fit.

```bash
python train.py manifest.csv --model updated --device cuda --out runs/feedback
python train.py manifest.csv --model static  --device cuda --out runs/static
python voidseek.py inputs/one.pdb --model updated --weights-dir runs/feedback --out checks/one
```

The last line is a reload check. Use separate unseen inputs to evaluate generalization. Choose `--device cpu` for a short integration run. This reference loader stores graphs in RAM. Both training and evaluation batch disjoint graphs with separate offsets for residues and tokens. The reference loader targets modest collections. The study used cached graphs and scheduled jobs for the larger experiments.

`network.py` implements attention, the two heads and the multi-task objective. At the same token positions, `static` routes the initial wall features back to residues, while `updated` routes the state after residue attention. Both use the updated state for the center head. Use `--model probe-updated` or `probe-static` for cleared 1.4 Å probe centers, `anchor-updated` or `anchor-static` for wall atoms and `alpha-updated` or `alpha-static` for Cα landmarks. The original `outward` offset control does not enforce clearance.

- Node statistics are fitted on training graphs alone. The defaults are four seeds (117, 323, 733, 1559), eight epochs per seed, batches of four, AdamW, weight decay 0.02, gradient norm limit 3 and a cosine learning-rate schedule from 0.0015 to 0.00008.
- The objective averages each term within a chain before averaging across chains. Contact cross-entropy gives known positive residues sevenfold weight. Token supervision includes center proximity, ligand-atom proximity and a smooth distance score. A displacement term uses smooth L1 loss within 7 Å and contributes with coefficient 0.13. See `objective` for exact boundaries.
- The report records per-seed loss and validation AP by epoch. The saved archive contains all four final fits and normalization statistics. Prediction averages logits and displacements before decoding. This is a fixed schedule with no stopping on the test set.

## 4. Isolate residue supervision

Changing the positions of tokens also changes their target displacements. Use this control to compare locations with the same residue labels and no coordinate loss.

```bash
python train.py manifest.csv --model updated --contact-only --out runs/contacts
```

The label archive now requires only `sequence`, `contact` and `known`. The validation AP values are in `training.json`. The research archive `updated.contacts.npz` omits the untrained coordinate head. The viewer and prediction commands require a jointly trained model. For the paper's paired comparisons run `python analysis/lossSummary46.py data`. The supplied data contain per-fit results and the ensemble scores for each protein. Training never uses those results.

### Incoming message controls

With `--model updated`, choose the content of each of the 16 incoming messages with `--sender`. Use a fresh output directory for each run. Both losses support this option. For example, use `python train.py manifest.csv --sender packing --out runs/packing` to fit with the joint loss. The edge, packing and initial controls produce research files with the sender name in the filename. They cannot be substituted for the default viewer weights.

| Option | State supplied alongside distance and direction |
| --- | --- |
| `edge` | Repeat the initial token state at every incoming edge |
| `packing` | Encode the 11 residue geometry attributes with the four standardized confidence and hydrophobicity attributes set to zero |
| `initial` | Encode all 15 residue attributes before local residue attention |
| `full` (default) | Read the residue after local attention |

These settings leave the residue branch, token locations and edges unchanged. The wall features still include chemical information. These controls measure the effect of changing one message input. They do not remove all sequence or chemical information from the network. The training report identifies the sender rule. Contact-only files omit the vote head, so they are unsuitable for site localization.

## 5. Check the implementation

```bash
python -m unittest discover -s tests -p test_training.py -v
```

This exercises a short fit and reload with deliberately synthetic labels, checks gradients and masking, and compares the trainable network with the shipped NumPy predictor. It does not estimate prediction accuracy. Training on other data, with a different loader, or with different hardware can change the resulting weights. The released checkpoints and reference predictions are the starting point for inference comparisons.
