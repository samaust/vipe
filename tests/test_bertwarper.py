"""The text encoder of GroundingDINO calls parts of BERT that transformers changes between releases."""

import pytest
import torch
from transformers import BertConfig, BertModel

from vipe.priors.track_anything.groundingdino.models.main.bertwarper import BertModelWarper

TOKENS = 12


@pytest.fixture
def bert() -> BertModel:
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=48
    )
    return BertModel(config).eval()


@torch.no_grad()
def test_same_as_bert(bert: BertModel) -> None:
    ids = torch.randint(1, 100, (2, TOKENS))
    mask = torch.ones_like(ids)
    mask[1, 8:] = 0
    expected = bert(input_ids=ids, attention_mask=mask)

    found = BertModelWarper(bert)(input_ids=ids, attention_mask=mask)

    torch.testing.assert_close(found.last_hidden_state[0], expected.last_hidden_state[0])
    torch.testing.assert_close(found.last_hidden_state[1, :8], expected.last_hidden_state[1, :8])
    torch.testing.assert_close(found.pooler_output, expected.pooler_output)


@torch.no_grad()
def test_phrases_do_not_see_each_other(bert: BertModel) -> None:
    """GroundingDINO gives a mask per token and positions that start again at each phrase."""
    ids = torch.randint(1, 100, (1, TOKENS))
    mask = torch.zeros(1, TOKENS, TOKENS, dtype=torch.bool)
    mask[:, :5, :5] = mask[:, 5:, 5:] = True
    positions = torch.cat([torch.arange(5), torch.arange(TOKENS - 5)])[None]
    other = ids.clone()
    other[:, 5:] = (ids[:, 5:] + 1) % 99 + 1
    warper = BertModelWarper(bert)

    first, second = (
        warper(input_ids=x, attention_mask=mask, position_ids=positions, token_type_ids=torch.zeros_like(x))
        for x in (ids, other)
    )

    torch.testing.assert_close(first.last_hidden_state[:, :5], second.last_hidden_state[:, :5])
    assert not torch.allclose(first.last_hidden_state[:, 5:], second.last_hidden_state[:, 5:])
