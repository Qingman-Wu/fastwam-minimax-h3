import torch

from fastwam.models.minimax_h3.segmented_attention import (
    SegmentedAttentionLayout,
    segmented_h3_state_action_attention,
)


def _attend(hidden: torch.Tensor) -> torch.Tensor:
    qkv = hidden.unsqueeze(2)
    layout = SegmentedAttentionLayout(
        h3_length=3,
        action_length=3,
        h3_valid=torch.ones(1, 3, dtype=torch.bool),
        action_valid=torch.ones(1, 3, dtype=torch.bool),
    )
    return segmented_h3_state_action_attention(
        qkv, qkv, qkv, layout
    ).squeeze(2)


def test_action_change_cannot_change_h3_or_state_outputs():
    hidden = torch.randn(
        (1, 7, 4), generator=torch.Generator().manual_seed(1)
    )
    changed = hidden.clone()
    changed[:, 4:] += 20
    baseline = _attend(hidden)
    perturbed = _attend(changed)
    assert torch.equal(baseline[:, :4], perturbed[:, :4])


def test_state_change_cannot_change_h3_but_changes_action():
    hidden = torch.randn(
        (1, 7, 4), generator=torch.Generator().manual_seed(2)
    )
    changed = hidden.clone()
    changed[:, 3] += 20
    baseline = _attend(hidden)
    perturbed = _attend(changed)
    assert torch.equal(baseline[:, :3], perturbed[:, :3])
    assert not torch.equal(baseline[:, 4:], perturbed[:, 4:])


def test_later_action_changes_earlier_action_output():
    hidden = torch.randn(
        (1, 7, 4), generator=torch.Generator().manual_seed(3)
    )
    changed = hidden.clone()
    changed[:, 6] += 20
    assert not torch.equal(_attend(hidden)[:, 4], _attend(changed)[:, 4])


def test_padded_queries_and_keys_do_not_contribute():
    hidden = torch.randn(
        (1, 7, 4), generator=torch.Generator().manual_seed(4)
    )
    qkv = hidden.unsqueeze(2)
    layout = SegmentedAttentionLayout(
        h3_length=3,
        action_length=3,
        h3_valid=torch.tensor([[True, True, False]]),
        action_valid=torch.tensor([[True, True, False]]),
    )
    output = segmented_h3_state_action_attention(qkv, qkv, qkv, layout)
    assert torch.count_nonzero(output[:, 2]) == 0
    assert torch.count_nonzero(output[:, 6]) == 0


def test_all_valid_h3_fast_path_matches_masked_path():
    qkv = torch.randn(
        (2, 7, 2, 4), generator=torch.Generator().manual_seed(5)
    )
    layout = SegmentedAttentionLayout(
        h3_length=3,
        action_length=3,
        h3_valid=torch.ones(2, 3, dtype=torch.bool),
        action_valid=torch.tensor(
            [[True, True, True], [True, True, False]]
        ),
    )
    masked = segmented_h3_state_action_attention(qkv, qkv, qkv, layout)
    fast = segmented_h3_state_action_attention(
        qkv,
        qkv,
        qkv,
        layout,
        h3_keys_are_all_valid=True,
    )
    torch.testing.assert_close(fast, masked)
