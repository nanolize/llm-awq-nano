import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Packed projections require CUDA")
def test_prefill_and_decode_with_the_same_weights_in_both_formats():
    from awq_inference_engine import gemm_forward_cuda, gemv_forward_cuda
    from awq.quantize.qmodule import WQLinear

    # Four output rows use unsigned weights 1, 3, 8 and 15 respectively.
    words = torch.tensor(
        [0x11111111, 0x33333333, -0x77777778, -1], dtype=torch.int32, device="cuda"
    )
    row_packed = words.repeat(32)[:, None].repeat(1, 128)
    packed_zeros = words.new_full((128, 1), 0x72727272)
    channel_scale = torch.tensor(
        [1, 0.5, 2, 0.25], dtype=torch.float16, device="cuda"
    ).repeat(32)
    group_scale = channel_scale.new_tensor([2, 0.5, 1, 1, 1, 1, 1, 1])
    scales = channel_scale[:, None] * group_scale

    # The interleaved format stores four rows per tile and pre-scales each zero.
    tiles = words.to(torch.int16).repeat_interleave(16).repeat(32, 16)
    zero_points = scales.new_tensor([2, 7] * 4)
    projection = WQLinear(4, 128, 1024, 128, False, "cuda")
    projection.load_state_dict(
        {
            "qweight": tiles,
            "scales": scales.T.contiguous(),
            "scaled_zeros": (-scales * zero_points).T.contiguous(),
        }
    )

    gains = scales.new_tensor([1, -1, 2, 0.5]).repeat(12)[:, None]
    tokens = scales.new_zeros((48, 1024))
    tokens[:, [127, 128, 1023]] = gains * scales.new_tensor([1, -2, 3])
    expected = gains * scales.new_tensor([-14, -3, 28, 10.5]).repeat(32)

    prefill = gemm_forward_cuda(tokens, row_packed, scales, packed_zeros, 128, 4)
    torch.testing.assert_close(prefill, expected, atol=1e-3, rtol=1e-4)
    torch.testing.assert_close(projection(tokens), expected, atol=1e-3, rtol=1e-4)

    for count in (7, 1):
        decode = gemv_forward_cuda(tokens[:count], row_packed, scales, packed_zeros, 128)
        torch.testing.assert_close(decode, expected[:count], atol=1e-3, rtol=1e-4)
        batched = tokens[:count].unsqueeze(0)
        torch.testing.assert_close(
            projection(batched), expected[:count].unsqueeze(0), atol=1e-3, rtol=1e-4
        )
