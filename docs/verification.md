# Verify a local installation

Run these commands from the source root in a fresh Python environment.

```bash
python -m pip install -e '.[test]'
python -m playwright install chromium
python -m pytest -q
python tests/browser.py
python tests/rankview_browser.py
```

The default tests run offline after dependency installation. They exercise polymer gaps, alternate conformers, cache mismatches, incomplete backbones, reference logits, rigid transforms with regenerated graphs, the CLI, file handling and loopback requests. The browser check opens the local site in headless Chromium, switches tasks, selects overlapping residues, checks filenames and downloads, and tests invalid input and chain selection. One encoder test is skipped unless its weights are available.

The live browser test also checks multi-chain scoring, cached switching and exports using two spatially separated copies of the bundled example. The test compares every reported residue in the second chain against independent scoring. The offline browser checks also cover a partial batch response, retries and incompatible score schemas. These fixtures test software correctness only. Its screenshot is saved as `multichain.png` alongside a requested capture.

The rank panel check uses a synthetic two-chain report. It checks that tied residues share their highest rank, selections survive partner changes, warnings follow the export scope, and the Guide opens at its first paragraph. Browser checks also cover keyboard controls and small viewports.

To compare the full sequence encoder against the cached example, download the encoder once and set its path. On a Unix-like host, run

```bash
partner-atlas fetch
export PARTNER_ATLAS_TEST_ESM="$HOME/.cache/partner_atlas/esm650.safetensors"
python -m pytest -q
python tests/browser.py --esm-path "$PARTNER_ATLAS_TEST_ESM" --capture docs/viewer.png
```

The browser test can rebuild the screenshot at the specified path. The checks use numerical tolerances for floating-point differences. A score difference near a tie can change a residue’s rank.

The encoder file is verified against SHA-256 `a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0`. The package verifies its bundled contact weights at load time. The installation does not need a GitHub token or an inference service.

## Time repeated predictions

Use the benchmark from the source distribution with a local encoder. To measure your own structure, add `--structure your.cif --chain A`. The default is the bundled 322-residue example.

```bash
python examples/benchmark.py --device cpu --repeat 7
python examples/benchmark.py --device cuda --repeat 7
```

The JSON includes the first uncached call and each timed repeat. Warm calls alternate between recomputing the sequence embedding and reading a checked local cache. Both paths include parsing, building the geometric graphs, running the contact model and preparing the output rows. File export, cache creation and the initial warm-up pair are excluded from the warm medians. GPU timings synchronize before and after each call. The script checks all eight score columns against the first call. Cache reuse is useful only when the sequence and observed row mapping match.

## Measure throughput across different proteins

Use a local folder of uncompressed structures. On a machine with CUDA, run

```bash
python examples/throughput.py --device cuda --workers 3 structures/*.cif
```

The script warms up both modes on the first file. It then scores blocks of up to 32 files twice, alternating which mode runs first. Adjust the number of files per block with `--block-size`. Each timed call includes parsing, fresh ESM-2 inference, graph construction, contact scores and output rows. It excludes exports and score comparisons. The script checks chain order, residue identifiers and every score. The throughput ratio divides total serial time by total overlapped time. Values above one favor overlap. The result depends on file sizes, CPU and GPU availability, and how fast the machine can read the structures.

The benchmark retains a block in memory for comparison. The regular `predict` command streams reports as chains finish. Use smaller blocks for large assemblies. Neither path combines different proteins in one graph.
