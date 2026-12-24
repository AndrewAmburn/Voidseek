# Contact model atlas-v0.1

This model ranks observed residues for eight interface classes. It takes the heavy atoms and sequence of a single receptor chain. It receives no ligand identity, pocket selector, partner coordinates, precomputed PeSTo predictions or multiple sequence alignment. Use it to prioritize residues for inspection. A high-scoring region alone provides no evidence of affinity, partner identity, metal species, hydration free energy or physiological binding.

## Architecture

1. The parser reads the first coordinate model. It keeps observed polymer residues with a carbon Cα and positive-occupancy heavy atoms. When multiple conformers are present, it selects the conformer with highest mean occupancy and retains shared atoms. A chain needs at least 10 observed residues and 25 heavy atoms.
2. Two graphs describe atom and residue neighborhoods. Six atom layers process 24 neighbors per atom. They use oriented first moments and contractions of traceless second moments to distinguish angular arrangements that can have similar distances.
3. Mean and attention pooling yield 128 features per residue. A frozen [ESM-2 650M](https://huggingface.co/facebook/esm2_t33_650M_UR50D) encoder supplies 1,280 sequence features from layer 33. Two residue layers combine structure and sequence at width 96. The model combines local and contextual scores.
4. The metal output also reads atom states after layers 2, 4 and 6. The small-molecule output limits the contextual contribution to `1.5 × tanh(context / 1.5)` and adds a learned correction. This explicit inference rule differs from the score used to train the correction. The correction is trained with gradients stopped at its inputs.

The compact checkpoint has 567,210 parameters. It averages the parameters from epochs 7 through 9 of one training run with seed 7701. Inference uses one contact network. The contact network operates directly on the two protein graphs. The earlier cavity-node model and pocket-center output remain in the original Voidseek release.

## Scope of supervision

The development pipeline mapped contacts from experimental structures onto receptor residues, then removed partner coordinates from the input. It combined homo- and heteromeric protein interfaces, and collected both DNA and RNA contacts under one nucleic-acid label. The metal class required at least two mapped residues per retained event. The water class describes water-mediated ligand contacts. General hydration, lipid binding and post-translational modifications are outside the label set.

The model was fit on 83,475 chains representing 35,433 accessions. The development split contained 1,206 chains from 546 accessions in 139 similarity groups. Multiple chains or depositions from an accession are correlated. The fitting objective combined balanced binary, ranking and conditional terms. Sequence features were frozen during training. The development split has been used repeatedly for model decisions.

For an eligible chain and class with observed positives, the development metric is average precision, the sum of precision at each distinct score threshold multiplied by the corresponding recall increment. Chain AP is averaged within accession. For group-weighted performance, accession means are averaged within each similarity group, followed by an equal-weight mean across groups. The eight classes have equal weight in the overall mean. Neither this package nor its bundled example constitutes a fresh test-set evaluation.

## Interpretation and limitations

- **Scope of a prediction.** The model supplies scores for every class, including classes with no known partner for the input protein. Each ranking is conditional on considering that class. Do not compare score magnitudes across classes or use zero as a universal cutoff.
- **Incomplete labels.** A residue unannotated on one structure can be a genuine contact on another. Different partners can use overlapping residues or different sites.
- **Conformation.** The input may be a bound, unbound or predicted structure. A change in side-chain geometry can change scores. The predicted example demonstrates the interface only. The model does not estimate how reliable an individual predicted structure is.
- **Sequence correspondence.** Polymer metadata allow missing coordinates to retain their place in the ESM-2 sequence. When unavailable, scoring uses the observed sequence. Check missing segments and chain IDs. Scores omit unobserved residues. Sequence positions and author numbering can differ. An mmCIF file with explicit polymer indices keeps those indices for graph distances and output even without a complete sequence. The encoder uses consecutive offsets into the observed sequence in that case. PDB files with SEQRES may require alignment to infer the missing positions, which can be ambiguous in repeated segments.
- **Incomplete backbone.** The local frame uses N, Cα and C coordinates. For missing N or C atoms, the model can approximate the direction from an adjacent Cα. Starting in 0.3.2, that fallback requires consecutive sequence positions and a Cα separation of at most 4.5 Å. Unavailable directions are set to zero. This corrects a training-time fallback that could span a gap or wrap between chain ends. Fully resolved backbones are unaffected. Predictions on Cα-only traces lack most of the geometric information used during training.
- **Assemblies.** The model processes each eligible chain separately. It cannot recover a specific partner arrangement or identify a particular interface between two named chains.

The repository packages inference, the fixed contact weights and tests. Rebuilding the supervised dataset and retraining the model require the research pipeline and are outside this release.
