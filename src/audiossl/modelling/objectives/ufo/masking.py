"""Inverse block masking helpers for EAT UFO pre-training."""

from __future__ import annotations

import math

import torch

from audiossl.rng import generator_device


def num_visible_tokens(*, time_patches: int, frequency_patches: int, mask_ratio: float) -> int:
    """Number of encoder slots per row: what a fully valid row keeps for ``mask_ratio``."""
    num_tokens = time_patches * frequency_patches
    return max(1, int(round(num_tokens * (1.0 - float(mask_ratio)))))


def inverse_block_masking(
    *,
    batch_size: int,
    time_patches: int,
    frequency_patches: int,
    mask_ratio: float,
    block_size: tuple[int, int],
    device: torch.device,
    generator: torch.Generator | None = None,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample inverse block masks over a 2-D patch grid — fully vectorized.

    Every row gets ``num_visible_tokens(...)`` encoder slots, so the student
    batch is rectangular. Visible tokens form spatially-contiguous blocks:
    random ``block_size`` blocks are placed in a random order and the cells
    revealed by the earliest blocks are kept until the row's visible budget is
    filled. Implemented with batched ``randint`` +
    ``scatter_reduce`` + ``argsort`` — no Python per-row loop and no
    ``.item()`` device→host syncs (the previous implementation issued tens of
    thousands of syncs per step).

    The visible budget of a row is ``round(valid * (1 - mask_ratio))``, at
    least 1 and never all of its valid cells when it has 2 or more. ``valid``
    counts the row's ``True`` cells in the boolean ``(B, N)`` ``valid_mask``,
    or the whole grid without one, so a clip is masked at the same ratio
    however far its batch pads it. Slots beyond the budget are surplus:
    callers must mask them for the encoder and drop its output there. Gather
    ``visible_mask`` at ``ids_keep`` to find the slots that count.

    Returns
    -------
    visible_mask : (B, N) bool
        ``True`` where the student encoder sees the token. Never padding.
    removal_mask : (B, N) bool
        ``~visible_mask``: masked tokens and padding. The frame loss covers
        ``removal_mask & valid_mask``.
    ids_restore : (B, N) long
        Permutation restoring shuffled tokens (visible, then the rest) to
        patch order.
    ids_keep : (B, K) long
        Patch index of each encoder slot (for a single gather): the row's
        visible tokens first, then its surplus slots.
    """
    if not (0.0 < float(mask_ratio) < 1.0):
        raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio!r}")

    num_tokens = time_patches * frequency_patches
    target_visible = num_visible_tokens(
        time_patches=time_patches,
        frequency_patches=frequency_patches,
        mask_ratio=mask_ratio,
    )
    block_t = min(int(block_size[0]), time_patches)
    block_f = min(int(block_size[1]), frequency_patches)
    cells_per_block = max(1, block_t * block_f)

    # Enough block placements to cover well past the visible budget after overlaps.
    num_blocks = 4 * math.ceil(target_visible / cells_per_block) + 16

    # Batched block top-left corners: (B, M).
    rng_device = generator_device(generator)
    start_t = torch.randint(
        0, max(time_patches - block_t + 1, 1), (batch_size, num_blocks),
        device=rng_device, generator=generator,
    ).to(device)
    start_f = torch.randint(
        0, max(frequency_patches - block_f + 1, 1), (batch_size, num_blocks),
        device=rng_device, generator=generator,
    ).to(device)

    # Cell offsets within a block: (cells_per_block,).
    off_i, off_j = torch.meshgrid(
        torch.arange(block_t, device=device),
        torch.arange(block_f, device=device),
        indexing="ij",
    )
    off_i = off_i.reshape(1, 1, -1)
    off_j = off_j.reshape(1, 1, -1)

    # Absolute flat cell index for every (row, block, offset): (B, M*cells_per_block).
    cell_t = start_t.unsqueeze(-1) + off_i
    cell_f = start_f.unsqueeze(-1) + off_j
    cell_idx = (cell_t * frequency_patches + cell_f).reshape(batch_size, -1)

    # Reveal order: block m reveals with priority m (earlier blocks win).
    order = (
        torch.arange(num_blocks, device=device, dtype=torch.float32)
        .view(1, num_blocks, 1)
        .expand(batch_size, num_blocks, cells_per_block)
        .reshape(batch_size, -1)
    )

    # Per-cell rank = min reveal order among covering blocks; uncovered stay high.
    rank = torch.full(
        (batch_size, num_tokens), float(num_blocks) + 1.0, device=device
    )
    rank.scatter_reduce_(1, cell_idx, order, reduce="amin", include_self=True)

    # Random tiebreak within equal ranks (and among uncovered cells).
    noise = torch.rand((batch_size, num_tokens), device=rng_device, generator=generator)
    if noise.device != device:
        noise = noise.to(device)
    score = rank + noise
    if valid_mask is not None:
        if valid_mask.dtype != torch.bool or tuple(valid_mask.shape) != (batch_size, num_tokens):
            raise ValueError(
                "inverse_block_masking expected boolean valid_mask of shape "
                f"{(batch_size, num_tokens)}, got {valid_mask.dtype} {tuple(valid_mask.shape)}"
            )
        score = score + (~valid_mask).to(score.dtype) * (float(num_blocks) + 2.0)

    ids_shuffle = torch.argsort(score, dim=1)  # first target_visible -> encoder slots
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :target_visible].contiguous()

    if valid_mask is None:
        valid_mask = torch.ones((batch_size, num_tokens), dtype=torch.bool, device=device)
    valid_counts = valid_mask.sum(dim=1, keepdim=True)
    row_visible = torch.round(valid_counts.to(torch.float64) * (1.0 - float(mask_ratio)))
    row_visible = torch.minimum(row_visible.to(torch.long), valid_counts - 1).clamp(min=1)
    visible_mask = (ids_restore < row_visible) & valid_mask
    removal_mask = ~visible_mask

    return visible_mask, removal_mask, ids_restore, ids_keep


def restore_patch_tokens(
    visible_tokens: torch.Tensor,
    *,
    mask_token: torch.Tensor,
    ids_restore: torch.Tensor,
    kept_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Restore full patch sequences by inserting mask tokens.

    ``kept_mask`` is a boolean ``(B, K)`` mask over ``visible_tokens``; slots
    marked ``False`` (surplus, not seen by the encoder) become mask tokens too.
    """
    batch_size, num_tokens = ids_restore.shape
    dim = visible_tokens.shape[-1]
    num_visible = visible_tokens.shape[1]
    num_masked = num_tokens - num_visible
    if num_masked < 0:
        raise ValueError("restore_patch_tokens received more visible tokens than total tokens")

    if kept_mask is not None:
        visible_tokens = torch.where(
            kept_mask.unsqueeze(-1), visible_tokens, mask_token.reshape(1, 1, dim)
        )
    expanded_mask = mask_token.reshape(1, 1, dim).expand(batch_size, num_masked, dim)
    full = torch.cat([visible_tokens, expanded_mask], dim=1)
    return torch.gather(
        full,
        dim=1,
        index=ids_restore.unsqueeze(-1).expand(-1, -1, dim),
    )


__all__ = [
    "inverse_block_masking",
    "num_visible_tokens",
    "restore_patch_tokens",
]
