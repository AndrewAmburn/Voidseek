"""Build the two local graphs from a receptor alone.

Geometry is accumulated in float64, then rounded to the input precisions of
the trained model. All distances are in ångströms.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .structure import AMINO_ACIDS, Chain


def _unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-8)


def _nearest(tree, points, k):
    """Sort by distance and atom index, including ties at the kth position."""
    distance, index = tree.query(points, k=min(tree.n, k + 1))
    if tree.n > k:
        ties = np.flatnonzero(distance[:, k] - distance[:, k - 1] < 1e-6)
        for i in ties:
            pool = np.asarray(tree.query_ball_point(points[i], distance[i, k] + 2e-6))
            radii = np.linalg.norm(tree.data[pool] - points[i], axis=1)
            order = np.lexsort((pool, radii.round(6)))[:k]
            index[i, :k] = pool[order]
            distance[i, :k] = radii[order]
        distance, index = distance[:, :k], index[:, :k]
    elif tree.n < k:
        # Same padding convention as training on short chains.
        padding = ((0, 0), (0, k - tree.n))
        distance = np.pad(distance, padding, mode="edge")
        index = np.pad(index, padding, mode="edge")
    order = np.lexsort((index, distance.round(6)), axis=1)
    return np.take_along_axis(distance, order, 1), np.take_along_axis(index, order, 1)


def _backbone(chain, xyz):
    """Return Cα, Cβ and local axes. Leave unavailable directions at zero."""

    def coordinates(name, fallback):
        mask = chain.names == name
        result = fallback.copy()
        result[chain.parents[mask]] = xyz[mask]
        return result

    ca = xyz[chain.names == b"CA"]
    # A neighboring Cα can approximate a missing N or C direction only along
    # a continuous peptide segment. Never wrap the chain at either terminus.
    step = np.diff(ca, axis=0)
    connected = (np.diff(chain.polymer_positions) == 1) & (np.linalg.norm(step, axis=1) <= 4.5)
    directions = _unit(step) * connected[:, None]
    n_fallback, c_fallback = ca.copy(), ca.copy()
    n_fallback[1:] -= directions
    c_fallback[:-1] += directions
    nitrogen = coordinates(b"N", n_fallback)
    carbon = coordinates(b"C", c_fallback)
    delta, offset = ca - nitrogen, carbon - ca
    pseudo = ca - 0.58273431 * np.cross(delta, offset) + 0.56802827 * delta - 0.54067466 * offset
    cb = coordinates(b"CB", pseudo)
    x = _unit(offset)
    z = _unit(np.cross(x, -delta))
    return ca, cb, np.stack([x, np.cross(z, x), z], axis=1)


def _contact_edges(chain, index, counts, side):
    """Pairwise atom distances and contact counts for each residue edge."""
    width = int(counts.max())
    if width > 256:
        raise ValueError(
            "A protein residue contains over 256 distinct heavy atoms. Check residue IDs."
        )
    # Each row is padded with an invalid atom, excluded from every reduction.
    slots = np.full((len(chain), width), len(chain.xyz), dtype=int)
    first = counts.cumsum() - counts
    slots[chain.parents, np.arange(len(chain.xyz)) - first[chain.parents]] = np.arange(
        len(chain.xyz)
    )
    grid = np.vstack((chain.xyz.astype(float), np.zeros((1, 3))))[slots]
    polar = np.isin(chain.elements, [7, 8, 16, 34])
    masks = np.stack([np.ones_like(side), polar, chain.elements == 6, side], axis=1)
    valid, polar, carbon, side = np.pad(masks, ((0, 1), (0, 0)))[slots].transpose(2, 0, 1)
    src, dst = np.arange(len(chain)).repeat(index.shape[1]), index.ravel()
    # Bound the 4D temporary even for large modified residues.
    chunk = max(1, min(2048, 500_000 // (width * width)))
    output = []
    for start in range(0, len(src), chunk):
        i, j = src[start : start + chunk], dst[start : start + chunk]
        diff = grid[i, :, None] - grid[j, None]
        squared = np.einsum("ijkl,ijkl->ijk", diff, diff)

        def minimum(left, right, i=i, j=j, squared=squared):
            mask = left[i, :, None] & right[j, None, :]
            return np.sqrt(np.where(mask, squared, 144).min((1, 2))).clip(max=12)

        d = minimum(valid, valid)
        p = minimum(polar, polar)
        near = ((squared < 25) & valid[i, :, None] & valid[j, None, :]).sum((1, 2))
        columns = [
            d / 12,
            p / 12,
            minimum(carbon, carbon) / 12,
            minimum(side, side) / 12,
            minimum(side, valid) / 12,
            minimum(valid, side) / 12,
            np.log1p(near) / 5,
        ]
        columns.extend(np.exp(-0.5 * ((d - r) / 0.75) ** 2) for r in (2.5, 3.5, 4.5, 6))
        columns.append(np.exp(-0.5 * ((p - 3.8) / 0.8) ** 2))
        output.append(np.stack(columns, axis=1))
    return np.concatenate(output).reshape(*index.shape, 12)


def _residue_graph(chain, xyz, ca, cb, frame, counts, side):
    """36 residue features and 30 pair features over 16 Cα neighbors."""
    tree = cKDTree(ca)
    dist, idx = _nearest(tree, ca, 16)
    center = (
        np.stack([np.bincount(chain.parents, weights=column) for column in xyz.T], axis=1)
        / counts[:, None]
    )
    ray = _unit(ca[idx] - ca[:, None])
    delta = chain.polymer_positions[idx] - chain.polymer_positions[:, None]
    distances = [
        np.linalg.norm(a[idx] - b[:, None], axis=-1) / 16
        for a, b in ((center, center), (cb, cb), (cb, ca), (ca, cb))
    ]
    edges = np.concatenate(
        [
            dist[..., None] / 16,
            np.einsum("nij,nkj->nki", frame, ray),
            np.einsum("nkij,nkj->nki", frame[idx], -ray),
            (frame[:, None] * frame[idx]).sum(-1),
            np.stack(
                [
                    np.sign(delta),
                    np.minimum(np.abs(delta), 20) / 20,
                    np.abs(delta) <= 1,
                    delta == 0,
                    *distances,
                ],
                axis=2,
            ),
            _contact_edges(chain, idx, counts, side),
        ],
        axis=2,
    )
    residue_type = np.eye(21)[[AMINO_ACIDS.index(code) for code in chain.residues]]
    directions = np.stack([_unit(cb - ca), center - ca], axis=1)
    density = [
        tree.query_ball_point(ca, radius, return_length=True) / scale
        for radius, scale in ((6, 8), (10, 30), (16, 100))
    ]
    asymmetry = [np.linalg.norm(ray[:, :k].mean(1), axis=-1) for k in (6, 12, 16)]
    n = len(chain)
    progress = np.arange(n) / n
    features = np.concatenate(
        [
            residue_type,
            np.einsum("nij,nkj->nki", frame, directions).reshape(n, 6),
            np.stack([*density, *asymmetry, progress, 1 - progress, np.full(n, np.log(n) / 8)], 1),
        ],
        axis=1,
    )
    return {"x": features.astype("f2"), "rr": idx, "er": edges.astype("f2")}


def _atom_graph(chain, xyz, ca, frames, side):
    """Four radial shells across five neighbor types, in each atom's residue frame."""
    parent, z = chain.parents, chain.elements
    code = np.asarray(list(chain.residues))[parent]
    sulfur = np.isin(z, [16, 34])
    chemistry = np.stack(
        [
            z == 6,
            z == 7,
            z == 8,
            sulfur,
            side,
            side & np.isin(code, list("FWYH")),
            side & np.isin(code, list("KR")) & (z == 7),
            side & np.isin(code, list("DE")) & (z == 8),
            side & np.isin(code, list("ACFIVLMWPY")),
        ],
        axis=1,
    )
    tree = cKDTree(xyz)
    n = len(xyz)
    distance, neighbors = _nearest(tree, xyz, min(49, n))
    # Bond directions for the angular layers are computed in the global frame.
    # Keep the self index for this step, just as in the feature cache.
    d, j = distance[:, :32], neighbors[:, :32]
    bonded = (d > 0.3) & (d < np.where(sulfur[:, None], 2.14, 1.88))
    axis = _unit((_unit(xyz[:, None] - xyz[j]) * bonded[..., None]).sum(1))

    d, j = distance[:, 1:], neighbors[:, 1:]
    frame = frames[parent]
    ray = np.einsum("nij,nkj->nki", frame, xyz[j] - xyz[:, None]) / np.maximum(d[..., None], 0.01)
    bond = (d > 0.35) & (d < np.where(sulfur[:, None], 2.16, 1.91))
    local_axis = -_unit(np.einsum("nk,nki->ni", bond.astype("f4"), ray))
    other = parent[j] != parent[:, None]
    groups = np.stack(
        [~other, other, other & (z[j] == 6), other & (z[j] == 7), other & (z[j] == 8)], axis=1
    ).astype("f4")
    centers = np.array([1.50, 2.85, 4.10, 5.85], dtype="f4")
    widths = np.array([0.34, 0.60, 0.83, 1.22], dtype="f4")
    radial = np.exp(-0.5 * ((d.astype("f4")[..., None] - centers) / widths) ** 2)
    counts = (groups @ radial).reshape(n, 20)
    vectors = (radial[..., None] * ray.astype("f4")[:, :, None, :]).reshape(n, -1, 12)
    moments = (groups @ vectors).reshape(n, 20, 3) / np.sqrt(1 + counts[..., None])
    projection = np.einsum("nki,ni->nk", moments, local_axis)
    offset = xyz - ca[parent]
    atom = np.concatenate(
        [
            chemistry,
            np.linalg.norm(offset, axis=1, keepdims=True) / 6,
            np.log1p(counts) / 3,
            np.linalg.norm(moments, axis=-1),
            projection,
            local_axis,
            np.einsum("nij,nj->ni", frame, offset) / 6,
            moments.reshape(n, 60),
        ],
        axis=1,
    )
    return {
        "atoms": atom.astype("f2"),
        "belongs": parent,
        "xyz": xyz.astype("f4"),
        "axis": axis.astype("f2"),
        "atom_idx": j[:, :24],
    }


def features(chain: Chain) -> dict[str, np.ndarray]:
    """Prepare both graphs with shared atom-to-residue indexing."""
    xyz = chain.xyz.astype(float)
    xyz -= xyz.mean(axis=0)
    counts = np.bincount(chain.parents)
    side = ~np.isin(chain.names, [b"CA", b"N", b"C", b"O", b"OXT"])
    ca, cb, frame = _backbone(chain, xyz)
    return {
        "count": counts,
        **_residue_graph(chain, xyz, ca, cb, frame, counts, side),
        **_atom_graph(chain, xyz, ca, frame, side),
    }
