# Partner Atlas 0.4.0

- Review input warnings for every chain in the export dialog. Distinguish sequence positions from author residue IDs when the structure has gaps.
- Compare a selected residue’s ranks for all eight interaction types. Switch partner classes from that panel to keep the residue selected.
- View short protein chains as unscored context. Check warnings for missing backbone oxygen or Cβ atoms before interpreting a ranking.
- Switch the active chain, view the surrounding chains in the file, and export one or all scored chains. Each chain is scored independently. The viewer checks that all chains use the same model, task order and score type before combining results.
- Use **Score all** to reuse ESM-2 features within a single upload when multiple chains have identical sequence and residue mappings. Each chain keeps its own geometry.
- Overlap CPU graph construction with inference using `partner-atlas predict --workers 3` or `Predictor.predict_many`. Predictions retain input order. The CLI streams CSV and JSON to a temporary file, then publishes the result only after all chains succeed.
- Reuse checked ESM-2 features with `--cache-dir` or `Predictor.save_embedding`. Coordinates are processed on every call. External autocast settings no longer change precision in either network.
- Keep deposited mmCIF sequence positions when polymer sequences are unavailable. Reject partial or ambiguous mappings to avoid silently changing residue numbers.
- Keep keyboard selection and the 3D marker synchronized when the ranking table scrolls under a stationary pointer.

The trained contact weights and eight partner classes are unchanged. Recheck results for incomplete polymer mappings or mixed-precision Python sessions. The default CLI remains serial and writes no sequence cache.

# Partner Atlas 0.3.2

- Clicks on overlapping residue markers follow the visible highlight. Selecting a residue and then clicking its marker keeps the same residue selected.
- Browser reports preserve the original upload name, including spaces and Unicode characters. CSV exports still protect spreadsheet cells.
- Missing backbone atoms no longer cause the local coordinate frame to wrap between chain ends or cross a gap. The viewer, CLI and JSON reports flag incomplete backbone geometry.

If a backbone N or C atom was missing beside a chain break or terminus, rerun that prediction. The trained weights and bundled example are unchanged.

# Partner Atlas 0.3.1

The mmCIF reader now uses the deposited canonical polymer sequence for ESM-2 when available. It retains modified residues declared as part of a protein chain even when the local residue table does not recognize them. Free ligands remain excluded.

If your mmCIF file contains modified amino acids, rerun the prediction and regenerate any cached embeddings from that structure. The contact model weights and bundled example are unchanged.

# Partner Atlas 0.3.0

This release replaces the single-task application with an eight-class residue contact predictor under the provisional name Partner Atlas.

- Run one compact contact model through Python, the batch CLI or the interactive local viewer.
- Inspect a rotatable Cα trace, per-class residue rankings and aligned sequence positions. Export tables and images.
- Run the TagT example offline using cached ESM-2 features. Use `partner-atlas fetch` once to enable other structures.
- Verify the installation against reference scores and run the test suite.

The new interface reports within-chain, within-class scores. It does not predict pocket centers. Earlier versions remain available in [Voidseek 0.2.0](https://github.com/AndrewAmburn/Voidseek/releases/tag/v0.2.0).

See the [model card](https://github.com/AndrewAmburn/Voidseek/blob/v0.3.1/docs/model.md) for limitations and the [installation guide](https://github.com/AndrewAmburn/Voidseek/blob/v0.3.1/README.md) to get started.
