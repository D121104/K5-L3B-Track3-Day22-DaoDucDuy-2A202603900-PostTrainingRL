"""S4: scalar Dr. GRPO loss with fixed-length normalization."""

from rlvr.objectives import clipped_token_loss


def dr_grpo_loss(ratios, advantages, mask, max_completion_length: int) -> float:
    """Average masked token losses over batch size times the configured length."""
    if type(max_completion_length) is not int or max_completion_length < 1:
        raise ValueError("max_completion_length must be a positive integer")
    if len(ratios) != len(advantages) or len(ratios) != len(mask):
        raise ValueError("Expected one advantage and mask row per completion")

    total = 0.0
    for token_ratios, advantage, flags in zip(ratios, advantages, mask):
        if len(token_ratios) != len(flags) or len(flags) > max_completion_length:
            raise ValueError("Invalid completion or mask length")
        for ratio, flag in zip(token_ratios, flags):
            if type(flag) is not int or flag not in (0, 1):
                raise ValueError("Mask entries must be integers 0 or 1")
            if flag:
                total += clipped_token_loss(ratio, advantage)

    return total / (len(ratios) * max_completion_length) if ratios else 0.0
