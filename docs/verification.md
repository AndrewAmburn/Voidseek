# Verify a local installation

Run these commands from the source root in a fresh Python environment.

```bash
python -m pip install -e '.[test]'
python -m playwright install chromium
python -m pytest -q
python tests/browser.py
```

The default tests run offline after dependency installation. They exercise parsing, incomplete backbones, reference logits, rigid transforms with regenerated graphs, the CLI, file handling and loopback requests. The browser check opens the local site in headless Chromium, switches tasks, selects overlapping residues, checks filenames and downloads, and tests invalid input and chain selection. One encoder test is skipped unless its weights are available.

To compare the full sequence encoder against the cached example, download the encoder once and set its path. On a Unix-like host, run

```bash
partner-atlas fetch
export PARTNER_ATLAS_TEST_ESM="$HOME/.cache/partner_atlas/esm650.safetensors"
python -m pytest -q
python tests/browser.py --esm-path "$PARTNER_ATLAS_TEST_ESM" --capture docs/viewer.png
```

The browser test can rebuild the screenshot at the specified path. The checks use numerical tolerances for floating-point differences. A score difference near a tie can change a residue’s rank.

The encoder file is verified against SHA-256 `a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0`. The package verifies its bundled contact weights at load time. The installation does not need a GitHub token or an inference service.
