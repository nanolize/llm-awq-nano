import math

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Rotary attention requires CUDA")


@pytest.mark.parametrize(
    ("neox", "key_index", "key_value", "mixed_values"),
    [(True, 0, -2, [4, 0, 2, 0]), (False, 9, 2, [6, 2, 0, -1])],
)
def test_second_token_reads_the_first_key_after_a_quarter_turn(
    neox, key_index, key_value, mixed_values
):
    from awq_inference_engine import single_query_attention

    query = torch.zeros((1, 1, 64), dtype=torch.float32, device="cuda")
    query[..., 0] = 8
    first_key = torch.zeros_like(query)
    first_key[..., 8] = math.log(3)
    second_key = torch.zeros_like(query)
    second_key[..., 8] = 2
    second_key[..., 63] = -1
    first_value = query.new_tensor([2, -2, 4, 1]).repeat(1, 1, 16)
    second_value = query.new_tensor([10, 6, -4, -3]).repeat(1, 1, 16)
    keys = query.new_full((1, 1, 16, 2, 4), 99)
    values = query.new_full((1, 1, 2, 64), 99)

    first = single_query_attention(
        query, first_key, first_value, keys, values, None, None, 0, 16, 1.0, math.pi / 2, neox
    )
    torch.testing.assert_close(first, first_value, atol=1e-5, rtol=3e-6)
    with pytest.raises(RuntimeError) as caught:
        single_query_attention(
            query, second_key, second_value, keys, values, None, query.new_zeros((2,)), 0
        )
    assert str(caught.value) == "alibi_slopes must have shape (nheads)"
    second = single_query_attention(
        query, second_key, second_value, keys, values, None, None, 1, 16, 1.0, math.pi / 2, neox
    )

    # Only the NeoX query rotates into coordinate 8, giving the first token
    # three times the attention weight of the second.
    expected = query.new_tensor(mixed_values).repeat(1, 1, 16)
    torch.testing.assert_close(second, expected, atol=1e-5, rtol=3e-6)
    rotated = torch.zeros_like(second_key)
    rotated[..., key_index] = key_value
    rotated[..., 63] = -1
    torch.testing.assert_close(keys[:, :, :, 0, :].reshape_as(query), first_key, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(keys[:, :, :, 1, :].reshape_as(query), rotated, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(values, torch.stack([first_value, second_value], dim=2), atol=1e-6, rtol=1e-6)


def test_cached_rotation_then_inverse_rotation_by_angles():
    from awq_inference_engine import fused_rope_with_pos_forward_func, rotary_embedding_neox

    original = torch.arange(1, 13, device="cuda", dtype=torch.float32).reshape(1, 1, 2, 6)
    query = original.clone()
    key = original.flip(-1)
    positions = torch.tensor([[1]], dtype=torch.int64, device="cuda")
    cache = original.new_tensor([[1, 1, 0, 0], [0, -1, 1, 0]])

    rotary_embedding_neox(positions, query, key, 6, cache)
    expected_query = original.new_tensor([[[[-3, -2, 1, -4, 5, 6], [-9, -8, 7, -10, 11, 12]]]])
    expected_key = original.new_tensor([[[[-4, -5, 6, -3, 2, 1], [-10, -11, 12, -9, 8, 7]]]])
    torch.testing.assert_close(query, expected_query, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(key, expected_key, atol=1e-6, rtol=1e-6)

    inverse_angles = original.new_tensor([[[-0.5, -1, -0.5, -1]]]) * math.pi
    unrotated = fused_rope_with_pos_forward_func(query, inverse_angles, False)
    torch.testing.assert_close(unrotated, original, atol=2e-6, rtol=1e-6)
