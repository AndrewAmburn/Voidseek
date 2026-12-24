# Partner Atlas

**Rank residues on a protein chain for eight kinds of molecular contact.** Drop a PDB or mmCIF into the local viewer, select a partner class and inspect the highest-ranked residues on the structure. The same model is available through a Python API and a batch command.

![The TagT example in the local viewer with small-molecule contacts ranked and linked to a rotatable protein trace](docs/viewer.png)

Partner Atlas is a working name. Version 0.4 adds multichain viewing, eight ranks for each residue, parallel graph preparation and an optional local cache for ESM-2 features. The [earlier Voidseek release](https://github.com/AndrewAmburn/Voidseek/releases/tag/v0.2.0) remains available with the cavity model, pocket-center outputs and original reproduction scripts.

## Run the example

Use Python 3.10–3.12 in a fresh virtual environment. From an unpacked source release or clone, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
partner-atlas serve
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell. A wheel installation also works. Install the wheel with `python -m pip install path/to/wheel.whl` in place of the source install.

The browser opens on the loopback address printed in the terminal. The bundled [TagT example](src/partner_atlas/example/NOTICE.md) runs the trained contact network on 322 residues using cached features from ESM-2. No account or model download is required after installation. Switch between partner classes, drag to rotate, scroll to zoom and click a residue in the structure, sequence or table. Export CSV, JSON or a PNG of the current view. Stop the viewer with Ctrl+C.

For a quick numerical check, run

```bash
partner-atlas example --device cpu --out example.csv
```

See the [full example output](docs/example.csv). The three highest small-molecule scores in this example should be Arg219, Asp119 and Arg118. These rankings illustrate the software, without establishing experimental binding.

## Score a new structure

Run the following command once to download and verify the frozen ESM-2 650M encoder, approximately 2.6 GB. The default cache is `~/.cache/partner_atlas/esm650.safetensors`. This is the only application command that requests a network download. You can instead supply an existing copy with `--esm-path`.

```bash
partner-atlas fetch
partner-atlas serve
```

The viewer accepts one uncompressed structure up to 32 MiB and sequences of up to 2,048 residues per chain. For larger inputs, the CLI reuses both networks across files. For a local PDB or mmCIF, use

```bash
partner-atlas predict protein.cif --chain A --out contacts.csv
partner-atlas predict first.pdb second.cif --device cpu --out contacts.json
partner-atlas serve --no-browser --port 8123
```

Use a fresh output path. Omitting `--chain` scores all eligible chains independently. Select `--device cuda` with a CUDA-enabled PyTorch installation. The default chooses CUDA when available and CPU otherwise. Long sequences can require substantial memory. The CLI uses full sequences without automatic truncation.

Use a structure with resolved backbone and side-chain atoms. The viewer, JSON report and CLI flag missing backbone N, C or O atoms, missing Cβ atoms on standard non-glycine residues and Cα-only traces. In Python, inspect `chain.input_warnings` after `read_chains`. A missing backbone atom near a chain end or break can change local rankings. For these inputs, regenerate scores with version 0.3.2 or later.

## Inspect a complex

1. Drop a PDB or mmCIF file on the viewer. Select the chain to display first. To process the whole file in one request, check **Score both chains now** or **Score all**. The option appears for 2–16 protein chains with at most 2,048 sequence residues each and 4,096 in total.
2. Switch **Active chain** to inspect another chain, or choose **Score remaining** to process the other eligible chains. You can stop after the current chain. Finished results remain available in the tab until you load a different structure or reload.
3. Toggle **Show other chains** to see the other protein traces in purple. Short protein chains below the minimum of 10 observed residues and 25 heavy atoms can appear for context. They are labeled as unscored and never enter batch predictions. They retain their coordinates from the first deposited model. The viewer does not build an assembly or infer chain pairs. For files with more than 12,000 observed residues, it displays one trace at a time.
4. Select a residue to compare its ranks across all eight partner classes. Choose a rank in the panel to switch classes while keeping that residue selected. Equal scores have the same rank. The panel labels the original author ID and shows how a sequence position relates to the observed residues when there are gaps.
5. Choose **Export** to save scores for the active chain or all scored chains in file order. Review each chain’s input warnings before saving. JSON retains those warnings. CSV contains the numerical table, and PNG preserves the current view.

**Score all** returns results together. When copies of a chain have identical sequences and residue mappings, the viewer computes ESM-2 features once for those copies. It rebuilds the graph for each chain and discards the shared features at the end of the request. For results as each chain finishes, leave the box unchecked and use **Score remaining**.

The model scores each chain independently. The background traces never enter the model. A residue ranked first on one chain cannot be compared directly with a residue ranked first on another.

## Batch prediction

For many independent structures, try `--workers 3` on a machine with spare CPU cores. The workers build geometric graphs while one copy of the predictor processes each chain in order. This can keep a GPU busy between predictions. It can also increase memory use or slow down a CPU-only run. The default is serial.

```bash
partner-atlas predict first.cif second.cif third.pdb --device cuda --workers 3 --out batch.csv
```

Output accumulates in a temporary file in the destination folder. If an input fails, the command leaves no partial report at the requested path.

When scoring several conformations or repeated chains, use `--cache-dir` to reuse ESM-2 features. The first call writes a file for each distinct sequence and residue mapping. The program recalculates the geometric features for each structure. Choose a private directory for sensitive proteins. By default, the program writes no embedding files.

```bash
partner-atlas predict open.cif closed.cif --chain A --cache-dir .chain-cache --out scores.csv
```

## Read the output

| Column | Residues ranked for |
| --- | --- |
| `protein` | Protein–protein interfaces, including homo- and heteromeric contacts |
| `small_molecule` | Small-molecule contacts |
| `cofactor` | Cofactor contacts |
| `metal` | Metal coordination sites |
| `peptide` | Peptide contacts |
| `nucleic_acid` | DNA or RNA contacts, combined |
| `carbohydrate` | Carbohydrate contacts |
| `water_bridge` | Water-mediated ligand contacts |

**Compare residues within one chain and one column.** Higher logits indicate a higher rank. The scores are uncalibrated, and a high rank alone cannot establish that a chain binds a particular partner. Several columns can rank the same residue highly.

CSV rows retain author chain ID, residue number, insertion code, one-letter amino acid, one-based sequence position and Cα coordinates in ångströms. The CLI JSON is an array of chain reports. The browser exports a single report for the active chain or an array when exporting all scored chains. Each report lists the task order for each residue's score vector.

For proteins with unresolved residues, prefer mmCIF with a full polymer sequence and explicit `label_seq_id` values. The output preserves gaps in those indices. When the polymer sequence is missing, ESM-2 sees only observed residues. When both the sequence and the indices are missing, positions count observed residues starting at 1. A partial index mapping or two unresolved amino acid identities at one position produce a help message so you can resolve the ambiguity before scoring.

## Python API

```python
from partner_atlas import Predictor

predictor = Predictor(device="auto")
rows = predictor.predict("protein.cif", chain="A")
for row in sorted(rows, key=lambda r: r["metal"], reverse=True)[:10]:
    print(row["chain"], row["number"], row["insertion"], row["residue"], row["metal"])
```

### Reuse sequence features

For several conformations of a chain, compute ESM-2 once. Each prediction still builds the geometric features from the supplied coordinates.

```python
from partner_atlas import Predictor, read_chains

model = Predictor()
first, = read_chains("first.cif", "A")
second, = read_chains("second.cif", "A")
cache = "chain-A.safetensors"
model.save_embedding(first, cache)
rows = model.predict_chain(second, embedding=cache)
```

The batch API snapshots each chain’s arrays when it receives them. This lets a generator reuse its coordinate buffer for successive conformations. To score an iterable of chains while keeping the model in memory, use

```python
from pathlib import Path
from partner_atlas import Predictor, read_chains

model = Predictor()
paths = sorted(Path("structures").glob("*.cif"))
items = ((p.name, chain) for p in paths for chain in read_chains(p))
for name, chain, rows in model.predict_many(items, workers=3):
    top = max(rows, key=lambda row: row["small_molecule"])
    print(name, chain.id, top["residue"], top["number"], top["insertion"])
```

The cache checks the sequence, observed positions, polymer numbering and encoder version. A missing loop or a substitution may require its own cache even if the two chains have the same number of observed residues. Use a new filename for each distinct mapping. Existing files are preserved. If you pass a NumPy array directly, you are responsible for matching its rows to the chain.

The release includes the [contact model](src/partner_atlas/_network.py), [input features](src/partner_atlas/_features.py), [weights](src/partner_atlas/weights/contact.safetensors), example, browser code and tests. See the [model card](docs/model.md) for training scope and limitations and [verification guide](docs/verification.md) for testing.

## License

[MIT](LICENSE) for the project code and compact contact weights. The example retains its own [CC BY 4.0 notice](src/partner_atlas/example/NOTICE.md). The external [ESM-2 checkpoint](https://huggingface.co/facebook/esm2_t33_650M_UR50D) is obtained separately. Third-party packages retain their respective licenses.
