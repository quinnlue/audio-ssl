"""Tests for EAT UFO masking helpers."""

from __future__ import annotations

import pytest
import torch

from audiossl.modelling.objectives.ufo.masking import inverse_block_masking, restore_patch_tokens


def test_inverse_block_masking_visible_fraction():
    visible, removal, ids_restore, ids_keep = inverse_block_masking(
        batch_size=2,
        time_patches=8,
        frequency_patches=8,
        mask_ratio=0.8,
        block_size=(2, 2),
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(0),
    )
    assert visible.shape == (2, 64)
    assert removal.shape == (2, 64)
    assert ids_restore.shape == (2, 64)
    assert visible.dtype == torch.bool
    assert torch.all(visible | removal)
    assert torch.all(~(visible & removal))
    visible_fraction = visible.float().mean(dim=1)
    assert torch.all(visible_fraction <= 0.35)


def test_inverse_block_masking_fixed_count_and_consistency():
    # Every row keeps exactly the fixed visible budget, and ids_keep / ids_restore
    # are mutually consistent with the boolean visible mask.
    b, t, f, ratio = 4, 8, 8, 0.8
    visible, removal, ids_restore, ids_keep = inverse_block_masking(
        batch_size=b,
        time_patches=t,
        frequency_patches=f,
        mask_ratio=ratio,
        block_size=(2, 2),
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(1),
    )
    n = t * f
    k = max(1, round(n * (1.0 - ratio)))
    # Fixed count of kept tokens per row.
    assert ids_keep.shape == (b, k)
    assert torch.all(visible.sum(dim=1) == k)
    # ids_keep indexes exactly the visible positions (no duplicates).
    gathered = torch.zeros_like(visible)
    gathered.scatter_(1, ids_keep, True)
    assert torch.equal(gathered, visible)
    # ids_restore is a valid permutation of every row.
    expected = torch.arange(n).expand(b, n)
    assert torch.equal(ids_restore.sort(dim=1).values, expected)


def _sample(valid_mask=None, seed=2):
    return inverse_block_masking(
        batch_size=3,
        time_patches=8,
        frequency_patches=4,
        mask_ratio=0.75,
        block_size=(2, 2),
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(seed),
        valid_mask=valid_mask,
    )


def test_inverse_block_masking_all_valid_mask_is_bit_identical():
    plain = _sample()
    masked = _sample(valid_mask=torch.ones(3, 32, dtype=torch.bool))
    for a, b in zip(plain, masked, strict=True):
        assert torch.equal(a, b)


def test_inverse_block_masking_prefers_valid_cells():
    # Row 0 all valid; rows 1 and 2 are padded. The slot count stays the
    # padded-grid budget (8), but each row sees round(0.25 * valid) cells, all
    # valid; surplus slots are not visible.
    valid = torch.ones(3, 32, dtype=torch.bool)
    valid[1, 16:] = False
    valid[2, 4:] = False
    visible, removal, _, ids_keep = _sample(valid_mask=valid)
    assert ids_keep.shape[1] == 8
    assert visible.sum(dim=1).tolist() == [8, 4, 1]
    assert not torch.any(visible & ~valid)
    assert torch.equal(visible | removal, torch.ones_like(visible))


def test_restore_patch_tokens_shape():
    visible = torch.randn(1, 3, 8)
    mask_token = torch.randn(8)
    ids_restore = torch.tensor([[2, 0, 1, 3, 4]])
    restored = restore_patch_tokens(
        visible,
        mask_token=mask_token,
        ids_restore=ids_restore,
    )
    assert restored.shape == (1, 5, 8)


def _expected_visible(valid_count: int, ratio: float) -> int:
    keep = max(1, round(valid_count * (1.0 - ratio)))
    return min(keep, valid_count - 1) if valid_count >= 2 else keep


@pytest.mark.parametrize("ratio", [0.5, 0.75, 0.8])
@pytest.mark.parametrize("time_patches", [16, 32, 64, 96])
def test_inverse_block_masking_visible_count_follows_valid_patches(ratio, time_patches):
    # A clip's masked share must not depend on how far the batch pads it.
    freq = 8
    valid_times = [16, 5, 1, time_patches]
    valid = torch.zeros(len(valid_times), time_patches * freq, dtype=torch.bool)
    for row, t in enumerate(valid_times):
        valid[row, : t * freq] = True
    visible, removal, ids_restore, ids_keep = inverse_block_masking(
        batch_size=len(valid_times),
        time_patches=time_patches,
        frequency_patches=freq,
        mask_ratio=ratio,
        block_size=(2, 2),
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(3),
        valid_mask=valid,
    )
    budget = max(1, round(time_patches * freq * (1.0 - ratio)))
    assert ids_keep.shape == (len(valid_times), budget)
    for row, t in enumerate(valid_times):
        expected = _expected_visible(t * freq, ratio)
        assert int(visible[row].sum()) == expected
        masked_share = float((removal[row] & valid[row]).sum()) / (t * freq)
        assert masked_share == pytest.approx(1.0 - expected / (t * freq))
    assert not torch.any(visible & ~valid)
    assert torch.equal(removal, ~visible)
    # Visible cells are the first slots of ids_keep; the rest are surplus.
    kept = torch.gather(visible, 1, ids_keep)
    counts = visible.sum(dim=1, keepdim=True)
    assert torch.equal(kept, torch.arange(budget).expand_as(kept) < counts)
    slots = torch.arange(ids_restore.shape[1])
    assert torch.equal(ids_restore.sort(dim=1).values, slots.expand_as(ids_restore))
    assert torch.equal(torch.gather(ids_restore, 1, ids_keep), slots[:budget].expand_as(ids_keep))


def test_inverse_block_masking_padded_row_keeps_the_first_revealed_valid_cells():
    # Padding only drops cells from the reveal order, so visible cells still form blocks.
    _, _, ids_restore, _ = _sample(seed=5)
    valid = torch.ones(3, 32, dtype=torch.bool)
    valid[:, 16:] = False
    visible, _, _, _ = _sample(valid_mask=valid, seed=5)
    first = ids_restore[:, :16].argsort(dim=1)[:, :4]
    expected = torch.zeros_like(visible).scatter(1, first, True)
    assert torch.equal(visible, expected)


def test_inverse_block_masking_short_clip_still_keeps_blocks():
    # 16 of 96 time patches are valid. Most visible cells touch another visible cell;
    # with the same number of cells drawn at random, about 54% do.
    valid = torch.zeros(64, 96 * 8, dtype=torch.bool)
    valid[:, : 16 * 8] = True
    visible, _, _, _ = inverse_block_masking(
        batch_size=64, time_patches=96, frequency_patches=8, mask_ratio=0.8, block_size=(2, 2),
        device=torch.device("cpu"), generator=torch.Generator().manual_seed(0), valid_mask=valid,
    )
    grid = torch.nn.functional.pad(visible.view(64, 96, 8), (1, 1, 1, 1))
    near = grid[:, :-2, 1:-1] | grid[:, 2:, 1:-1] | grid[:, 1:-1, :-2] | grid[:, 1:-1, 2:]
    assert near[visible.view(64, 96, 8)].float().mean() > 0.95


@pytest.mark.parametrize("ratio", [0.1, 0.5, 0.8])
@pytest.mark.parametrize("valid_count", [1, 2])
def test_inverse_block_masking_one_and_two_patch_clips(ratio, valid_count):
    valid = torch.zeros(2, 32, dtype=torch.bool)
    valid[0, :valid_count] = True
    valid[1, 8 : 8 + valid_count] = True
    visible, removal, _, _ = inverse_block_masking(
        batch_size=2,
        time_patches=8,
        frequency_patches=4,
        mask_ratio=ratio,
        block_size=(2, 2),
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(0),
        valid_mask=valid,
    )
    assert visible.sum(dim=1).tolist() == [1, 1]
    assert not torch.any(visible & ~valid)
    # A two-patch clip always has one patch to predict.
    assert (removal & valid).sum(dim=1).tolist() == [valid_count - 1] * 2


def test_restore_patch_tokens_masks_surplus_slots():
    visible = torch.randn(1, 3, 8)
    mask_token = torch.randn(8)
    ids_restore = torch.tensor([[2, 0, 1, 3, 4]])
    kept_mask = torch.tensor([[True, False, True]])
    restored = restore_patch_tokens(
        visible, mask_token=mask_token, ids_restore=ids_restore, kept_mask=kept_mask
    )
    # Slot 0 -> position 1, slot 1 (surplus) -> position 2, slot 2 -> position 0.
    assert torch.equal(restored[0, 1], visible[0, 0])
    assert torch.equal(restored[0, 0], visible[0, 2])
    for position in (2, 3, 4):
        assert torch.equal(restored[0, position], mask_token)
