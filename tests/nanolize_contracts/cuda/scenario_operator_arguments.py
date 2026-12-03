import torch


def scenario_legacy_gemv_with_int16_weight_words():
    from awq_inference_engine import gemv_forward_cuda

    tokens = torch.zeros((1, 1024), dtype=torch.float16, device="cpu")
    weights = torch.zeros((4, 128), dtype=torch.int16, device="cpu")
    scales = tokens.new_ones((4, 8))
    zeros = torch.zeros((4, 1), dtype=torch.int32, device="cpu")
    return gemv_forward_cuda(tokens, weights, scales, zeros, 128)


def scenario_fused_rotary_input_without_a_head_axis():
    from awq_inference_engine import fused_rope_with_pos_forward_func

    tokens = torch.zeros((1, 1, 4), dtype=torch.float32, device="cpu")
    angles = tokens.new_zeros((1, 1, 4))
    return fused_rope_with_pos_forward_func(tokens, angles, False)
