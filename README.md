# Partner Atlas

**Rank residues on a protein chain for eight kinds of molecular contact.** Drop a PDB or mmCIF into the local viewer, select a partner class and inspect the highest-ranked residues on the structure. The same model is available through a Python API and a batch command.

![The TagT example in the local viewer with small-molecule contacts ranked and linked to a rotatable protein trace](docs/viewer.png)

Partner Atlas is a working name. The 0.3 series introduces a new task and interface. Use 0.3.1 or later for mmCIF inputs containing modified amino acids. The [earlier Voidseek release](https://github.com/AndrewAmburn/Voidseek/releases/tag/v0.2.0) remains available with the cavity model, pocket-center outputs and original reproduction scripts.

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

The viewer accepts one uncompressed structure up to 32 MiB and a selected sequence of up to 2,048 residues. The CLI processes multiple files sequentially while reusing model weights. For a local PDB or mmCIF, use

```bash
partner-atlas predict protein.cif --chain A --out contacts.csv
partner-atlas predict first.pdb second.cif --device cpu --out contacts.json
partner-atlas serve --no-browser --port 8123
```

Use a fresh output path. Omitting `--chain` scores all eligible chains independently. Select `--device cuda` with a CUDA-enabled PyTorch installation. The default chooses CUDA when available and CPU otherwise. Long sequences can require substantial memory. The CLI uses full sequences without automatic truncation.

Use a structure with resolved backbone and side-chain atoms. The viewer, JSON report and CLI flag incomplete backbone geometry and Cα-only traces. In Python, inspect `chain.input_warnings` after `read_chains`. A missing backbone atom near a chain end or break can change local rankings. For these inputs, regenerate scores with version 0.3.2 or later.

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

CSV rows retain author chain ID, residue number, insertion code, one-letter amino acid, one-based sequence position and Cα coordinates in ångströms. The CLI JSON is an array of chain reports. The browser exports one selected chain report. Each report lists the task order for each residue's score vector.

## Python API

```python
from partner_atlas import Predictor

predictor = Predictor(device="auto")
rows = predictor.predict("protein.cif", chain="A")
for row in sorted(rows, key=lambda r: r["metal"], reverse=True)[:10]:
    print(row["chain"], row["number"], row["insertion"], row["residue"], row["metal"])
```

The release includes the [contact model](src/partner_atlas/_network.py), [input features](src/partner_atlas/_features.py), [weights](src/partner_atlas/weights/contact.safetensors), example, browser code and tests. See the [model card](docs/model.md) for training scope and limitations and [verification guide](docs/verification.md) for testing.

## License

[MIT](LICENSE) for the project code and compact contact weights. The example retains its own [CC BY 4.0 notice](src/partner_atlas/example/NOTICE.md). The external [ESM-2 checkpoint](https://huggingface.co/facebook/esm2_t33_650M_UR50D) is obtained separately. Third-party packages retain their respective licenses.
