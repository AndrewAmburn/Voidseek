"""Single-chain contact ranking from atom directions and residue context."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _mlp(n_in: int, hidden: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.SiLU(), nn.Dropout(0.14), nn.Linear(hidden, n_out)
    )


def _harmonic2(v: Tensor) -> Tensor:
    """Five coordinates for the symmetric traceless part of vvᵀ."""
    x, y, z = v.unbind(-1)
    return torch.stack(
        (
            (x * x - y * y) / math.sqrt(2),
            (2 * z * z - x * x - y * y) / math.sqrt(6),
            math.sqrt(2) * x * y,
            math.sqrt(2) * x * z,
            math.sqrt(2) * y * z,
        ),
        dim=-1,
    )


def _edge_inputs(batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Distances, bond-axis alignment and first and second angular bases."""
    idx, xyz = batch["atom_idx"], batch["xyz"]
    axis, parent = batch["axis"], batch["belongs"]
    offset = xyz[idx] - xyz[:, None]
    distance = offset.norm(dim=-1).clamp_min(0.01)
    ray = offset / distance[..., None]
    orientations = torch.stack(
        (
            (axis[:, None] * ray).sum(-1),
            -(axis[idx] * ray).sum(-1),
            (axis[:, None] * axis[idx]).sum(-1),
        ),
        dim=-1,
    )
    radii = distance.new_tensor([1.4, 2.1, 2.8, 3.4, 4.1, 4.9, 5.8, 7.2])
    radial = torch.exp(-0.5 * ((distance[..., None] - radii) / 0.6) ** 2)
    same = parent[idx] == parent[:, None]
    edges = torch.cat((radial, orientations, same[..., None], distance[..., None] / 10), 2)
    unit = F.normalize(offset, dim=-1)
    basis = torch.cat((unit.transpose(1, 2).contiguous(), _harmonic2(unit).transpose(1, 2)), 1)
    # Preserve the edge precision the readout learned during training.
    return edges.half().float(), basis


class _AngularShape(nn.Module):
    """Contract eight second moments with the bond axis and with themselves."""

    def __init__(self) -> None:
        super().__init__()
        self.mix = nn.Linear(32, 8, bias=False)
        self.inject = nn.Linear(16, 96, bias=False)

    def forward(self, moments: Tensor, axis2: Tensor) -> Tensor:
        q = self.mix(moments)
        length = (q.square().sum(1) + 1e-6).sqrt()
        axial = (q * axis2[:, :, None]).sum(1)
        return self.inject(torch.cat((length, axial), dim=-1))


class _AtomLayer(nn.Module):
    """Update atom states and transport four vector channels to the next layer."""

    def __init__(self) -> None:
        super().__init__()
        self.node = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 48))
        self.filter = nn.Sequential(nn.Linear(13, 32), nn.SiLU(), nn.Linear(32, 32))
        self.refine = nn.Sequential(nn.Linear(160, 96), nn.SiLU(), nn.Linear(96, 64))
        self.select = nn.Linear(32, 4, bias=False)
        self.modulate = nn.Linear(12, 32, bias=False)

    def forward(
        self,
        x: Tensor,
        idx: Tensor,
        edge: Tensor,
        basis: Tensor,
        axis: Tensor,
        axis2: Tensor,
        previous: Tensor | None,
        shape: _AngularShape,
    ) -> tuple[Tensor, Tensor]:
        key, values = self.node(x).split((16, 32), dim=-1)
        kernels = self.filter(edge)
        if previous is not None:
            rays = basis[:, :3].transpose(1, 2)[..., None]
            vi, vj = previous[:, None], previous[idx]
            alignment = torch.cat(
                ((vi * rays).sum(2), -(vj * rays).sum(2), (vi * vj).sum(2)), dim=-1
            )
            kernels = kernels + self.modulate(alignment)
        score = (key[:, None] * key[idx]) * 0.25 + kernels[:, :, :16]
        weights = torch.sigmoid(score) * torch.tanh(kernels[:, :, 16:])
        gated = (weights[..., None] * values[idx].view(*idx.shape, 16, 2)).flatten(-2)
        gated = gated / math.sqrt(idx.shape[1])
        moments = torch.bmm(basis, gated)
        first = moments[:, :3]
        length = (first.square().sum(1) + 1e-6).sqrt()
        axial = (first * axis[:, :, None]).sum(1)
        vectors = self.select(first)
        if previous is not None:
            vectors = vectors + 0.25 * previous
        vectors = vectors / (vectors.square().sum(1, keepdim=True) + 0.04).sqrt()
        hidden = self.refine[0](torch.cat((x, gated.sum(1), length, axial), dim=-1))
        hidden = hidden + shape(moments[:, 3:], axis2)
        return x + self.refine[2](self.refine[1](hidden)), vectors


def _pool_atoms(keys: Tensor, values: Tensor, parent: Tensor, n: int) -> Tensor:
    """Eight attention heads normalize independently over atoms of each residue."""
    index = parent[:, None].expand_as(keys)
    maximum = keys.new_full((n, 8), -torch.inf).scatter_reduce_(0, index, keys, "amax")
    exp = (keys - maximum[parent]).exp()
    total = keys.new_zeros((n, 8)).scatter_add_(0, index, exp)
    weights = exp / total[parent].clamp_min(1e-8)
    return keys.new_zeros((n, 8, 8)).index_add_(0, parent, weights[..., None] * values)


class _ResidueAttention(nn.Module):
    """Four-head attention over spatial residue neighbors with pair features."""

    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 96, bias=False))
        self.kv = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 192, bias=False))
        self.edge = nn.Sequential(nn.Linear(30, 40), nn.SiLU(), nn.Linear(40, 100))
        self.o = nn.Sequential(nn.Linear(96, 96), nn.Dropout(0.14))
        self.ff = nn.Sequential(nn.LayerNorm(96), _mlp(96, 192, 96), nn.Dropout(0.14))

    def forward(self, x: Tensor, idx: Tensor, geometry: Tensor) -> Tensor:
        n, k = idx.shape
        query = self.q(x).view(n, 1, 4, 24)
        keys, values = self.kv(x)[idx].view(n, k, 2, 4, 24).unbind(2)
        bias = self.edge(geometry).view(n, k, 4, 25)
        logits = (query * keys).sum(-1) / math.sqrt(24) + bias[..., 0]
        context = (logits.softmax(1)[..., None] * (values + bias[..., 1:])).sum(1)
        x = x + self.o(context.flatten(1))
        return x + self.ff(x)


class _SmallMoleculeCorrection(nn.Module):
    """Adjust the local score after combining atom and residue representations."""

    def __init__(self) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(164), nn.Linear(164, 48), nn.SiLU(), nn.Linear(48, 24)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 2)
        )

    def forward(self, features: Tensor, context: Tensor, raw: Tensor) -> Tensor:
        return self.head(torch.cat((self.project(features), context, raw), 1))[:, 0]


class ContactNetwork(nn.Module):
    """One forward pass returns eight uncalibrated ranking scores per residue."""

    def __init__(self) -> None:
        super().__init__()
        self.init = nn.Sequential(nn.Linear(136, 64), nn.SiLU(), nn.Linear(64, 64))
        self.chem = nn.Sequential(nn.Linear(21, 32), nn.SiLU(), nn.Linear(32, 64))
        self.sequence = nn.Sequential(nn.LayerNorm(1280), nn.Dropout(0.14), nn.Linear(1280, 96))
        self.layers = nn.ModuleList(_AtomLayer() for _ in range(6))
        self.shape = nn.ModuleList(_AngularShape() for _ in range(6))
        self.after = nn.LayerNorm(64)
        self.queries = nn.Linear(64, 8)
        self.values = nn.Linear(64, 64)
        self.local = _mlp(128, 96, 8)
        self.readout = nn.Sequential(nn.LayerNorm(128), _mlp(128, 96, 96))
        self.res = _mlp(36, 96, 96)
        self.across = nn.ModuleList(_ResidueAttention() for _ in range(2))
        self.scores = nn.Sequential(nn.LayerNorm(96), _mlp(96, 96, 8))
        self.coef = nn.Parameter(torch.full((8,), 0.5))
        self.metal = nn.Sequential(nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 1, bias=False))
        self.correction = _SmallMoleculeCorrection()

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        x, parent, count = batch["x"], batch["belongs"], batch["count"]
        context = self.res(x) + self.sequence(batch["esm"])
        atom = self.init(batch["atoms"]) + self.chem(x[:, :21])[parent]
        edge, basis = _edge_inputs(batch)
        axis = batch["axis"]
        axis2 = _harmonic2(axis)
        vectors = None
        scales = []
        for i, (layer, shape) in enumerate(zip(self.layers, self.shape)):
            atom, vectors = layer(atom, batch["atom_idx"], edge, basis, axis, axis2, vectors, shape)
            if i in (1, 3):
                scales.append(self.after(atom))
        atom = self.after(atom)

        summed = atom.new_zeros((len(x), 64)).index_add_(0, parent, atom)
        pooled = _pool_atoms(
            self.queries(atom), self.values(atom).reshape(-1, 8, 8), parent, len(x)
        )
        evidence = torch.cat((summed / count[:, None], pooled.flatten(1)), dim=1)
        context = context + self.readout(evidence)
        for layer in self.across:
            context = layer(context, batch["rr"], batch["er"])
        broad = self.scores(context)
        raw = broad + self.coef * self.local(evidence)

        # The metal score combines atom states from layers 2, 4 and 6.
        metal = self.metal(torch.cat([*scales, atom], dim=1)).flatten()
        raw[:, 3] += metal.new_zeros(len(x)).index_add_(0, parent, metal) / count
        correction = self.correction(torch.cat((evidence, x), 1), context, raw)
        # Only the small-molecule score limits the contribution of wider context.
        change = 1.5 * torch.tanh(broad[:, 1] / 1.5) - broad[:, 1]
        raw[:, 1] += change + correction
        return raw
