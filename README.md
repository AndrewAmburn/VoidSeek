# VoidSeek

**Rank potential small-molecule contacts on a protein structure.** VoidSeek learns from both the protein and the gaps between its atoms. It takes a prepared protein chain and returns a score for each residue, the sampled points in nearby cavities and up to three candidate binding-site centers. It needs no ligand, known pocket, sequence alignment or external inference service.

![Two views of the same section of TagT. Diamonds show positions sampled in the gaps on the left. Heavy atoms are shown on the right.](docs/negative-space.png)

The release includes the four-fit structure-only ensemble, two matched controls, an interactive viewer, command-line inference, GPU batching, and the data and scripts to reconstruct the figures. **This is an inference and evaluation release.** It does not train new models.

## Quick start

Use Python 3.12 in a clean environment. On Windows use the Python launcher and activate `.venv\Scripts\activate` instead. The weights are included as NumPy arrays.

```bash
git clone https://github.com/AndrewAmburn/VoidSeek.git
cd VoidSeek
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
- The **CSV** button downloads the active list. Contact logits are scores for ranking within the chain, not calibrated probabilities.
- Files are processed in memory. No remote assets or cloud inference are used. Stop with Ctrl+C. For a headless session use `python viewer.py --no-browser --port 8710` and open the printed address locally. Do not expose this development server to a network.

## Prepare an input

Use a single PDB-format model with one protein chain, standard heavy atoms, a Cα for every residue and contiguous residue numbers starting at 1. Use Å units, conventional fixed-width columns, occupancies, B factors and element symbols. Resolve alternate conformers, insertion codes and missing residues before use. Keep the map back to original author residue numbering. Convert mmCIF upstream. Multi-chain complexes are outside this interface. Renumbering through unresolved regions can make distant residues look sequential.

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
| `outward` | Offset probes | Updated probe features |

The static model still updates tokens for the coordinate head. Offset probes can come close to protein atoms and do not represent a solvent-accessible surface. Each checkpoint bundles four fits and the matching frozen normalization statistics. The contextual model and external baselines appear in the results tables only. They require separate inputs, model weights and software.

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

### Performance on 206 prepared chains

| Configuration | Median process time | Chains per second |
| --- | ---: | ---: |
| VoidSeek, 1 CPU worker | 22.62 s | 9.11 |
| VoidSeek, 6 CPU workers | 6.72 s | 30.65 |
| VoidSeek, 6 builders and H100, batch 8 | 6.91 s | 29.83 |
| P2Rank 2.5.1, 1 thread | 44.78 s | 4.60 |
| P2Rank 2.5.1, 6 threads | 17.34 s | 11.88 |

Three fresh launches each on Xeon Platinum 8462Y+ hosts. Includes file I/O, graph construction and startup. P2Rank used AlphaFold mode without visualizations. Output formats differ. Timings describe the benchmark implementation before additional file validation. With PyTorch loaded and output writing excluded, H100 median elapsed time was 4.14 s. We repeated all configurations with the public parser checks enabled. Median times were 22.81 s on one CPU, 6.79 s with six workers and 6.97 s with six workers plus an H100. P2Rank took 44.21 and 16.85 s. The repeat confirmed every top-32 ranking across backends. CPU is a good first choice for small workloads. See [CPU timings](data/times38.csv), [GPU timings](data/cold38.csv) and [backend agreement](data/parity38.csv).

## Architecture and evidence

![Residue-to-token attention and the two network outputs](docs/architecture.png)

The encoder samples Delaunay circumcenters near protein heavy atoms, scores their surroundings and filters nearby points. A token has a coordinate and a vector of wall features. It has no prescribed volume. Local residue attention precedes residue-to-token and token-to-residue updates. The network combines scalar summaries and directional moments. A contact head scores residues. An equivariant displacement head proposes coordinates. Finite precision and discrete sampling can affect the graph after a rigid transformation.

On 273 original test proteins, giving each of 150 similarity groups equal weight, updating cavity tokens increased mean per-protein contact AP from **0.506 to 0.569**. At a fixed budget of 32 residues, mean contact recall rose from 62.8% to 68.7%. Center localization did not improve consistently. Contact labels are incomplete and AP depends on their prevalence. Use the rankings as hypotheses for inspection. They are not evidence of binding, specificity, affinity or a ligand pose.

## Reproduction and checks

```bash
python reproduce.py
python -m unittest discover -s tests -v
python -m pip install -r requirements-figures.txt
python render_figures.py
```

`reproduce.py` validates the data and weight hashes and reconstructs grouped estimates with the standard library. `render_figures.py` writes all six plots as SVG and PNG in `figures/`. The tests check rankings, logits, coordinate agreement, static versus updated positions, multiprocessing, malformed inputs and local upload handling. The PyTorch test is optional and runs automatically if Torch is installed. See [the data dictionary](DATA.md) for the evaluation units, resources and limitations.

## License and credit

Jason Andrew Amburn. [MIT](LICENSE) covers the original implementation, weights and derived results. The [example structure](examples/README.md) is from AlphaFold DB under CC BY 4.0. Its original terms apply. External databases and models remain subject to their respective terms. No third-party predictor weights or private research logs are included.
