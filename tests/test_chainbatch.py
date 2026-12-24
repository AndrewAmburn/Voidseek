"""Bounded, file-ordered chain scoring with request-local ESM-2 reuse."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from partner_atlas import Predictor, read_chains
from partner_atlas._chainbatch import MAX_CHAINS, MAX_SEQUENCE, can_batch, score_all
from partner_atlas.report import EXAMPLE, score


@pytest.fixture
def chain():
    return read_chains(EXAMPLE / "Q7WY78.pdb")[0]


def test_same_sequence_different_geometry(chain, monkeypatch):
    # Nonalphabetic order, changed side-chain coordinates and different numbering.
    moved = chain.xyz.copy()
    moved[chain.names == b"CB"] += (1.0, -0.5, 0.25)
    other = replace(chain, id="Z", xyz=moved, numbers=tuple(i + 1000 for i in chain.numbers))
    predictor = Predictor("cpu")
    matrix = np.load(EXAMPLE / "embedding.npy", allow_pickle=False)
    embed = Mock(return_value=matrix)
    monkeypatch.setattr(predictor, "embed", embed)
    chains = [other, chain]
    expected = [score(predictor, item, "two.pdb", embedding=matrix) for item in chains]
    actual = score_all(predictor, chains, "two.pdb")
    assert actual == expected
    embed.assert_called_once_with(other)
    left, right = (r["residues"] for r in actual)
    assert left[0]["num"] == right[0]["num"] + 1000
    assert any(a["scores"] != b["scores"] for a, b in zip(left, right, strict=True))


def test_exact_maps_and_request_scope(chain):
    a = replace(chain, sequence=chain.sequence + "AA")
    b = replace(a, id="B", sequence=chain.sequence + "AG")
    c = replace(a, id="C", positions=a.positions + 1)
    d = replace(a, id="D", label_positions=a.polymer_positions + 1)
    e = replace(a, id="", positions=a.positions.astype(np.int64))
    chains = [a, b, c, d, e, replace(d, id="F"), replace(a, id="G")]
    model = Mock(spec=Predictor)
    # Simulate an encoder reusing the same backing buffer between calls.
    buffer = np.empty((len(chain), 1280), dtype=np.float16)
    values = {"A": 1, "B": 2, "C": 3, "D": 4, "": 1, "F": 4, "G": 1}

    def embed(item):
        buffer.fill(values[item.id])
        return buffer

    def predict(item, embedding):
        assert (embedding == values[item.id]).all()
        embedding.fill(0)
        return []

    model.embed.side_effect = embed
    model.predict_chain.side_effect = predict
    for _ in range(2):
        results = score_all(model, chains, "synthetic")
        assert [r["chain"] for r in results] == list(values)
    assert [call.args[0] for call in model.embed.call_args_list] == [a, b, c, d] * 2


def test_complete_file_limits_before_inference(chain):
    model = Mock(spec=Predictor)
    maximum = replace(chain, sequence="A" * MAX_SEQUENCE)
    other = replace(maximum, id="B")
    assert can_batch([maximum, other])
    many = [
        replace(chain, id=str(i), sequence="A" * 250, positions=chain.positions[:250])
        for i in range(MAX_CHAINS + 1)
    ]
    assert can_batch(many[:-1])
    for chains in (
        [],
        [chain],
        [chain, chain],
        [chain, replace(other, sequence="A" * (MAX_SEQUENCE + 1))],
        [maximum, other, replace(chain, id="C")],
        many,
    ):
        assert not can_batch(chains)
        with pytest.raises(ValueError, match="Score all requires"):
            score_all(model, chains, "example")
    model.embed.assert_not_called()
    model.predict_chain.assert_not_called()


def test_failed_batch_retries_without_stale_embeddings(chain):
    model = Mock(spec=Predictor)
    model.embed.return_value = np.zeros((len(chain), 1280), dtype=np.float16)
    model.predict_chain.side_effect = [[], RuntimeError("contact scoring failed"), [], [], []]
    chains = [chain, replace(chain, id="B"), replace(chain, id="C")]
    with pytest.raises(RuntimeError, match="contact scoring failed"):
        score_all(model, chains, "input.pdb")
    assert model.predict_chain.call_count == 2
    assert len(score_all(model, chains, "input.pdb")) == 3
    assert model.embed.call_count == 2
