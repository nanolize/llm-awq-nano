import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Normalization requires CUDA")
def test_offset_and_constant_tokens_in_normalized_gates_and_int8_outputs():
    from awq_inference_engine import layernorm_forward_cuda, rms_norm_general, silu_and_mul

    # The second row shifts the first by four. The last row has zero variance.
    inputs = torch.tensor(
        [[[-3, 3], [1, 7], [-1, -1]]], dtype=torch.float16, device="cuda"
    ).repeat_interleave(32, dim=-1)
    weight = inputs.new_tensor([4, 8]).repeat_interleave(32)
    floating = torch.full_like(inputs, float("nan"))
    layernorm_forward_cuda(inputs, weight, floating, 7.0)
    expected = inputs.new_tensor(
        [[[-3, 6], [0.7071068, 9.899495], [-1.4142136, -2.8284271]]]
    )
    torch.testing.assert_close(floating, expected.repeat_interleave(32, dim=-1), atol=2e-3, rtol=1e-3)

    gated = silu_and_mul(floating)
    expected_gates = inputs.new_tensor([[[-0.8540], [4.6875], [0.7822]]])
    torch.testing.assert_close(gated, expected_gates.repeat(1, 1, 32), atol=1e-3, rtol=1e-3)

    codes = torch.full_like(inputs, -99, dtype=torch.int8)
    scales = inputs.new_full((3,), -1)
    bias = inputs.new_tensor([2, -1]).repeat_interleave(32)
    rms_norm_general(codes, inputs, weight, bias, scales, 7.0)
    centered = codes.new_tensor([[[-25, 127], [-25, 127], [127, -64]]])
    assert torch.equal(codes, centered.repeat_interleave(32, dim=-1))
    torch.testing.assert_close(
        scales, inputs.new_tensor([5 / 127, 5 / 127, 2 / 127]), atol=3e-5, rtol=1e-3
    )

    rms_norm_general(codes, inputs, weight, bias, inputs.new_tensor([32]), 7.0, False)
    fixed = codes.new_tensor([[[-96, 127], [-96, 127], [0, 0]]])
    assert torch.equal(codes, fixed.repeat_interleave(32, dim=-1))
