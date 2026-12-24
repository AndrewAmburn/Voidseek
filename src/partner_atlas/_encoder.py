"""Read the local ESM-2 650M checkpoint in the same layout used for training."""

from __future__ import annotations

from pathlib import Path

import esm
import numpy as np
import torch
from safetensors.torch import load_file

from .structure import Chain

# Encoder block names in fair-esm and in the published safetensors file.
_COMPONENTS = {
    "self_attn_layer_norm": "attention.LayerNorm",
    "self_attn.k_proj": "attention.self.key",
    "self_attn.q_proj": "attention.self.query",
    "self_attn.v_proj": "attention.self.value",
    "self_attn.out_proj": "attention.output.dense",
    "self_attn.rot_emb": "attention.self.rotary_embeddings",
    "fc1": "intermediate.dense",
    "fc2": "output.dense",
    "final_layer_norm": "LayerNorm",
}


def _source_key(name: str) -> str:
    if name in ("embed_tokens.weight", "lm_head.weight"):
        return "esm.embeddings.word_embeddings.weight"
    if name.startswith("layers."):
        _, index, tail = name.split(".", 2)
        component, parameter = tail.rsplit(".", 1)
        return f"esm.encoder.layer.{index}.{_COMPONENTS[component]}.{parameter}"
    if name.startswith("emb_layer_norm_after."):
        return "esm.encoder." + name
    if name.startswith("contact_head."):
        return "esm." + name
    return name


class SequenceEncoder:
    """Run the full chain once and select layer 33 at each observed position."""

    def __init__(self, checkpoint: Path, device: str) -> None:
        weights = load_file(checkpoint, device="cpu")
        # Replace all parameters with file-backed tensors instead of allocating a
        # second 650M-parameter copy on the CPU.
        with torch.device("meta"):
            model = esm.model.esm2.ESM2(33, 1280, 20, alphabet="ESM-1b", token_dropout=True)
        state = {key: weights[_source_key(key)] for key in model.state_dict()}
        model.load_state_dict(state, strict=True, assign=True)
        self.model = model.eval().requires_grad_(False).to(device)
        self.tokenize = self.model.alphabet.get_batch_converter()
        self.device = device

    @torch.inference_mode()
    def __call__(self, chain: Chain) -> np.ndarray:
        _, _, tokens = self.tokenize([(chain.id, chain.sequence)])
        if tokens.shape[1] != len(chain.sequence) + 2:
            raise ValueError("ESM-2 tokenization changed the sequence length.")
        values = self.model(tokens.to(self.device), repr_layers=[33])["representations"][33]
        # Token zero is <cls>, so one-based sequence positions index directly.
        indices = torch.as_tensor(chain.positions, device=self.device, dtype=torch.long)
        embedding = values[0].index_select(0, indices).half().cpu().numpy()
        if not np.isfinite(embedding).all():
            raise FloatingPointError("ESM-2 produced a nonfinite embedding.")
        return embedding
