# Voidseek

**Rank potential small-molecule contacts on a protein structure.** Voidseek learns from both the protein and the gaps between its atoms. It takes a prepared protein chain and returns a score for each residue, the sampled points in nearby cavities and up to three candidate binding-site centers. It needs no ligand, known pocket, sequence alignment or external inference service.

![Two views of the same section of TagT. Diamonds show positions sampled in the gaps on the left. Heavy atoms are shown on the right.](docs/negative-space.png)

The release includes the four-fit structure-only ensemble, eight control ensembles, an interactive viewer, command-line inference, GPU batching, and the data and scripts to reconstruct the figures. A [PyTorch training guide](TRAINING.md) explains how to fit the compact networks on your own labels.

## Quick start

Use Python 3.12 in a clean environment. On Windows use the Python launcher and activate `.venv\Scripts\activate` instead. The weights are included as NumPy arrays.

```bash
git clone https://github.com/AndrewAmburn/Voidseek.git
cd Voidseek
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python voidseek.py examples/Q7WY78.pdb --out outputs/example
python viewer.py
```

The [example](examples/README.md) is an AlphaFold DB model of TagT from the validation partition. Expect 322 residues, 137 tokens, three centers and Leu78 at the top of the list. Compare your output with [the reference files](examples/expected). Reusing an existing output directory is disabled to protect previous results.

### Explore a structure

The viewer runs the same CPU ensemble on your machine. It binds to `127.0.0.1` only. Drag a PDB file onto the window or click **Drop PDB or browse**. Choose the input source before loading a new file. The demo always uses predicted confidence.

- Drag or use arrow keys to rotate. Scroll or use + and − to zoom. Reset restores the initial view.
- Toggle the chain and tokens independently. Select a row or a point to locate it. Diamonds mark negative-space coordinates. Orange marks the 32 highest-ranked residues. Purple rings mark model proposals.
- Click **Trace Figure 1** in the TagT example. The graph links Val160 to token 56 and that token to Ile272. Follow a connection by selecting a name. With any residue or token selected, **Neighbors** lists both directions. The two neighbor lists can differ.
- Choose **Tokens**, pick a position, then **Inspect wall**. Rotate the 24 nearest heavy atoms. Select an atom to see its identity and distance from the token. The rings in **Both** mark the 16 residue neighbors. Neighbors describe the input graph, not a causal explanation.
- Under **Contacts**, enable **Compare ranks** to see how each residue moves between separately trained static and updated models at the same token coordinates. Positive values indicate a move toward rank 1. For example, Leu235 moves from rank 7 to rank 2 in TagT.
- The **CSV** button downloads the active list. Contact logits are scores for ranking within the chain, not calibrated probabilities.
- Files are processed in memory. No remote assets or cloud inference are used. Stop with Ctrl+C. For a headless session use `python viewer.py --no-browser --port 8710` and open the printed address locally. Do not expose this development server to a network.

## Prepare an input

The viewer can select one chain of a multichain PDB. A prediction always uses the selected chain alone. Read the original author numbers on the plot or in the `pdb_residue` column of the contact CSV. The `residue` column is the internal one-based index. Partner chains, HETATM records and waters are excluded. An interface pocket may therefore be incomplete.

For the command line, use a single chain numbered 1 through N. To prepare chain B and write an index map, run

```bash
python prepare.py structure.pdb --chain B --out prepared
python voidseek.py prepared/chain.pdb --experimental --out outputs/chainB
```

Use one model with standard heavy atoms, Å units, fixed-width columns, occupancies, B factors and element symbols. The importer preserves author numbering and insertion codes in `prepared/residues.csv`. It rejects a missing Cα or successive Cα distances outside 2.5–4.5 Å. Inspect unresolved loops and choose a single alternate conformation in advance. Convert mmCIF upstream. Do not renumber across missing segments.

The reader retains ATOM records with blank, A or 1 alternate location and occupancy at least 0.5. Hydrogen and deuterium are removed by element field. HETATM records, including ligands, waters and metals, are ignored. For predicted inputs the B-factor column must encode pLDDT from 0 to 100. For experimental inputs add `--experimental` to use constant confidence 90. This convention does not estimate experimental uncertainty.

The input guard allows 40–2,500 residues. The additional benchmark panels span 84–812. Exceptionally sparse or degenerate structures may fail geometric construction. The viewer limits a file to 5 MB. The parser cannot validate every chemical error.

## Outputs and model variants

| File | Meaning |
| --- | --- |
| `residues.csv` | Rank, 1-based input residue number, amino acid, contact logit |
| `positions.csv` | Initial token coordinates in the input frame, before learned displacement |
| `centers.csv` | Up to three predicted centers in rank order, in the same frame |

```bash
python voidseek.py examples/Q7WY78.pdb --model static --out outputs/static
python voidseek.py examples/Q7WY78.pdb --model outward --out outputs/outward
```

| Model | Sample positions | Information returned to residues |
| --- | --- | --- |
| `updated` (default) | Prioritized cavity points | Tokens updated with neighboring residue features |
| `static` | Same positions | Initial wall features |
| `probe-updated` and `probe-static` | Locally clear centers of 1.4 Å probes | Updated or initial |
| `anchor-updated` and `anchor-static` | Nearest available wall atoms | Updated or initial |
| `alpha-updated` and `alpha-static` | Cα atoms spaced along the sequence | Updated or initial |
| `outward` | Offset probes | Updated probe features |

Each static model still updates tokens for the coordinate head. Offset probes can come close to protein atoms and do not represent a solvent-accessible surface. Each checkpoint bundles four fits and the matching frozen normalization statistics. The contextual model and external baselines appear in the results tables only. They require separate inputs, model weights and software.

## Scale to a directory

```bash
python batch.py examples --workers 1 --out outputs/cpu
python batch.py examples --workers 6 --device cuda --batch-size 8 --out outputs/gpu
```

CPU is the default. The second command requires a CUDA-capable PyTorch installation. Install a compatible build using [PyTorch's selector](https://pytorch.org/get-started/locally/). The optional `--device torch-cpu` uses the packed PyTorch path without CUDA. Files are sorted by name. Use only one input type per directory. Batch output includes a summary, ranked residues and centers for each chain. Use the single-file CLI to write the initial positions as well.

Graph construction runs on the CPU. A bounded queue feeds the accelerator without padding. Residue and token indices use different offsets so messages never cross graphs. The API yields predictions in input order.

```python
from pathlib import Path
from batch import predict_many

for path, (sequence, logits, centers, tokens) in predict_many(
    sorted(Path("examples").glob("*.pdb")), workers=1
):
    print(path.name, len(sequence), logits.argmax()+1, centers.shape)
```

When using multiple processes in Python, call the iterator inside an `if __name__ == "__main__":` block.

### How many workers?

Start with CPU workers for small jobs. If a GPU is available, try batches of eight chains for larger runs. Each cell below is the median time in seconds over three fresh processes. Timing includes startup, reading prepared files, graph construction and output. The file formats differ between tools.

| Configuration | 32 chains | 256 chains | 2,048 chains | Chains/s at 2,048 |
| --- | ---: | ---: | ---: | ---: |
| Voidseek, 1 CPU worker | 5.14 | 41.51 | 334.16 | 6.13 |
| P2Rank, 1 CPU thread | 12.59 | 80.23 | 617.47 | 3.32 |
| Voidseek, 6 CPU workers | 2.14 | 12.64 | 90.28 | 22.68 |
| P2Rank, 6 CPU threads | 6.97 | 27.34 | 177.64 | 11.53 |
| Voidseek, 6 CPU workers + H100 | 4.41 | 10.77 | 60.45 | 33.88 |

The jobs used Xeon Platinum 8462Y+ processors. P2Rank 2.5.1 ran in AlphaFold mode without visualizations. Nested subsets of training files were selected by accession hash. No labels were used. The separate CPU and GPU jobs selected the same top 32 residues on all 2,048 inputs. On Q08638 only, two residues tied on CPU and swapped ranks 31 and 32 on GPU. See [raw and summarized timings](DATA.md#scaling-and-device-checks) for details and benchmark commands.

## Architecture and evidence

![Residue-to-token attention and the two network outputs](docs/architecture.png)

The encoder samples Delaunay circumcenters near protein heavy atoms, scores their surroundings and filters nearby points. A token has a coordinate and a vector of wall features. It has no prescribed volume. Local residue attention precedes residue-to-token and token-to-residue updates. The network combines scalar summaries and directional moments. A contact head scores residues. An equivariant displacement head proposes coordinates. Finite precision and discrete sampling can affect the graph after a rigid transformation.

On 273 original test proteins, giving each of 150 similarity groups equal weight, updating cavity tokens increased mean per-protein contact AP from **0.506 to 0.569**. At a fixed budget of 32 residues, mean contact recall rose from 62.8% to 68.7%. Center localization did not improve consistently. Contact labels are incomplete and AP depends on their prevalence. Use the rankings as hypotheses for inspection. They are not evidence of binding, specificity, affinity or a ligand pose.

**Does the location matter?** With the same token budget and learning rule, moving cavity tokens to the nearest available protein atoms reduced AP to 0.496. An alternative way to sample the empty space, using the centers of locally unobstructed probes, gave 0.561. The same qualitative result held on two additional panels. See [the paired comparisons](data/geometry_summary45.csv) for uncertainty and the corresponding controls.

## Reproduction and checks

```bash
python reproduce.py
python analysis/check.py
python -m unittest discover -s tests -v
python -m pip install -r requirements-figures.txt
python render_figures.py
```

`reproduce.py` validates the data and weight hashes and reconstructs grouped estimates with the standard library. `analysis/check.py` reconstructs residue metrics and the paired intervals for the main controls. `render_figures.py` writes all seven plots as SVG and PNG in `figures/`. The tests check rankings, logits, coordinate agreement, static versus updated positions, multiprocessing, malformed inputs and local upload handling. Tests of the trainable and packed networks run automatically with PyTorch installed. For the figure environment used in this release, install `requirements-replay.txt` in a clean Python 3.12 environment. The optional [browser check](tests/explorer.py) runs the demonstration, neighborhood navigation, CSV export and file upload in Chromium CI. See [the data dictionary](DATA.md) for the evaluation units, resources and limitations.

## License and credit

Jason Andrew Amburn. [MIT](LICENSE) covers the original implementation, weights and derived results. The [example structure](examples/README.md) is from AlphaFold DB under CC BY 4.0. Its original terms apply. External databases and models remain subject to their respective terms. No third-party predictor weights or private research logs are included.
