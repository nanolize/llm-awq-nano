import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="INT8 projections require CUDA")
def test_raw_and_gelu_activations_reuse_the_same_projection_buffers():
    from awq_inference_engine import (
        gelu_and_quant,
        invoke_quant,
        w8a8_gemm_forward_cuda,
        w8a8_gemm_fuse_bias_forward_cuda,
    )

    inputs = torch.tensor(
        [[-2, -1, 0, 1, 2, -3, 3, 0], [-1, -0.5, 0, 0.5, 1, 2, 4, -4]],
        dtype=torch.float16,
        device="cuda",
    ).repeat(1, 40)
    quantized = torch.full_like(inputs, -99, dtype=torch.int8)
    token_scales = inputs.new_full((2,), -1)
    table = quantized.new_zeros((68, 320))
    weights = table[:64]
    weights[:, [0, 67, 133, 318]] = quantized.new_tensor(
        [[1, -1, 2, -2], [-3, 2, -1, 1]]
    ).repeat(32, 1)
    channel_scales = inputs.new_tensor([0.5, 1.5]).repeat(32)
    output = inputs.new_full((2, 64), float("nan"))

    invoke_quant(quantized, inputs, token_scales)
    raw_codes = quantized.new_tensor(
        [[-85, -42, 0, 42, 85, -127, 127, 0], [-32, -16, 0, 16, 32, 64, 127, -127]]
    )
    assert torch.equal(quantized, raw_codes.repeat(1, 40))
    torch.testing.assert_close(
        token_scales, inputs.new_tensor([3 / 127, 4 / 127]), atol=2e-5, rtol=1e-3
    )
    w8a8_gemm_forward_cuda(quantized, weights, channel_scales, token_scales, output)
    raw_projection = inputs.new_tensor([[-7.5, 21.015625], [-2.740234375, 9.0234375]])
    torch.testing.assert_close(output, raw_projection.repeat(1, 32), atol=2e-3, rtol=1e-3)

    gelu_and_quant(quantized, inputs, token_scales, torch.empty_like(inputs))
    gelu_codes = quantized.new_tensor(
        [[-2, -7, 0, 36, 83, 0, 127, 0], [-5, -5, 0, 11, 27, 62, 127, 0]]
    )
    assert torch.equal(quantized, gelu_codes.repeat(1, 40))
    torch.testing.assert_close(
        token_scales, inputs.new_tensor([2.9961 / 127, 4 / 127]), atol=2e-5, rtol=1e-3
    )
    bias = inputs.new_tensor([-2, 3]).repeat(32)
    w8a8_gemm_fuse_bias_forward_cuda(quantized, weights, channel_scales, token_scales, output, bias)
    gelu_projection = inputs.new_tensor([[-5.4453125, 10.2578125], [-4.30078125, 7.8203125]])
    torch.testing.assert_close(output, gelu_projection.repeat(1, 32), atol=2e-3, rtol=1e-3)
