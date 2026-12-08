import pytest

from submission.stretch.dr_grpo import dr_grpo_loss
from submission.stretch.json_verifier import verify_json_answer


@pytest.mark.parametrize(("text", "answer"), [
    ('{"net_quantity": 12}', 12),
    ('{"net_quantity": -2}', -2),
])
def test_json_accepts_correct_integer(text, answer):
    assert verify_json_answer(text, answer) == 1.0


@pytest.mark.parametrize(("text", "answer"), [
    ('{"net_quantity": 11, "net_quantity": 12}', 12),
    ('{"net_quantity": true}', 1),
    ('{"net_quantity": false}', 0),
    ('{"net_quantity": 13}', 12),
    ('{"net_quantity": 12.0}', 12),
    ('{"net_quantity": "12"}', 12),
    ('[{"net_quantity": 12}]', 12),
    ('{"other": 12}', 12),
    ('{"net_quantity": 12} trailing text', 12),
    ('{"net_quantity": 12, "extra": NaN}', 12),
])
def test_json_rejects_invalid_or_incorrect_answers(text, answer):
    assert verify_json_answer(text, answer) == 0.0


def test_json_rejects_truncated_completion():
    assert verify_json_answer('{"net_quantity": 12}', 12, truncated=True) == 0.0


def test_dr_grpo_matches_hand_calculation_and_ignores_padding():
    advantages = [1.0, -1.0]
    ratios = [[1.0], [1.0, 1.0]]
    assert dr_grpo_loss(ratios, advantages, [[1], [1, 1]], 3) == pytest.approx(1 / 6)

    padded = [[1.0, 0.1, 0.2], [1.0, 1.0, 5.0]]
    mask = [[1, 0, 0], [1, 1, 0]]
    assert dr_grpo_loss(padded, advantages, mask, 3) == pytest.approx(1 / 6)


def test_dr_grpo_uses_clip_and_configured_length():
    # Token loss is -1.2 after clipping; denominator is 1 * 4.
    assert dr_grpo_loss([[1.5]], [1.0], [[1]], 4) == pytest.approx(-0.3)


def test_dr_grpo_rejects_mask_shape_mismatch():
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0]], [1.0], [[1, 0]], 3)
