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
