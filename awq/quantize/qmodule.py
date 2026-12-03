import torch
from torch import nn

import awq_inference_engine as engine
from awq.utils.int4 import pack_intweight


def make_divisible(c, divisor):
    return -(-c // divisor)


def calculate_zeros_width(in_features, group_size=128, pack_num=8):
    if group_size < 128 and group_size not in (32, 64):
        raise NotImplementedError
    alignment = max(1, 128 // group_size)
    groups = in_features // group_size
    return make_divisible(groups, alignment * pack_num) * alignment


class ScaledActivation(nn.Module):
    def __init__(self, module, scales):
        super().__init__()
        self.act, self.scales = module, nn.Parameter(scales.detach())

    def forward(self, x):
        factor = self.scales.reshape(1, 1, -1).to(x.device)
        return self.act(x) / factor


class WQLinear(nn.Module):
    def __init__(self, w_bit, group_size, in_features, out_features, bias, dev, dtype=torch.float16):
        super().__init__()
        if w_bit != 4:
            raise NotImplementedError("Only 4-bit are supported for now.")
        self.w_bit, self.split_k_iters, self.interleave = w_bit, 8, 4
        self.in_features, self.out_features = in_features, out_features
        self.group_size = in_features if group_size == -1 else group_size
        assert not in_features % self.group_size and not out_features % 8
        shape = (out_features // 4, (in_features // 4) * 4)
        self.register_buffer("qweight", torch.zeros(shape, device=dev, dtype=torch.int16))
        width = 8 * calculate_zeros_width(in_features, self.group_size)
        for key in ("scales", "scaled_zeros"):
            self.register_buffer(key, torch.zeros(width, out_features, device=dev, dtype=dtype))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, device=dev, dtype=dtype))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear, w_bit, group_size, init_only=False, scales=None, zeros=None):
        weight = linear.weight.detach()
        output = cls(w_bit, group_size, linear.in_features, linear.out_features,
                     linear.bias is not None, weight.device, weight.dtype)
        if init_only:
            return output
        assert scales is not None and zeros is not None
        width = 8 * calculate_zeros_width(linear.in_features, group_size)
        channels, groups = scales.shape
        def padded(values):
            matrix = values.new_zeros(width, channels)
            matrix[:groups].copy_(values.T)
            return matrix
        output.scales = padded(scales)
        if linear.bias is not None:
            output.bias = linear.bias.clone().to(scales.dtype)
        # Materialize integers in row batches to bound temporary memory for wide projections.
        used = linear.in_features // group_size
        factors = output.scales.T[:, :used].expand(weight.size(0), -1)
        group_ids = torch.arange(used, device=scales.device)
        offsets = (scales * zeros)[:, group_ids].expand_as(factors)
        ints = torch.empty_like(weight, dtype=torch.int32)
        for first in range(0, weight.size(0), 256):
            rows = slice(first, first + 256)
            values = weight[rows].reshape(-1, used, group_size)
            codes = (values + offsets[rows, :, None]) / factors[rows, :, None]
            ints[rows].copy_(codes.round_().flatten(1))
        output.qweight = pack_intweight(ints, 4, 64)
        output.scaled_zeros = padded(-(scales * zeros.int().float()).to(scales.dtype))
        return output

    @torch.no_grad()
    def forward(self, x):
        count = x.numel() // x.size(-1)
        tensors = (x, self.qweight, self.scales, self.scaled_zeros)
        if count >= 8:
            result = engine.gemm_forward_cuda_new(*tensors)
        else:
            result = engine.gemv_forward_cuda_new(*tensors, count, self.out_features,
                                                   self.in_features, self.group_size)
        return result if self.bias is None else result + self.bias

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, w_bit={self.w_bit}, group_size={self.group_size}")
