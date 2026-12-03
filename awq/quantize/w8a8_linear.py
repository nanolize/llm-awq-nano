import torch
from torch import nn
import awq_inference_engine as engine
from tqdm import tqdm

from awq.utils.module import set_op_by_name


def _step(values, maximum):
    return values.abs().amax(-1, keepdim=True).clamp_min_(1e-5).div_(maximum)


class W8A8OF16LinearStaticScale(nn.Module):
    def __init__(self, in_features, out_features, bias=True, scale=1.0, params_dtype=None):
        super().__init__()
        self.out_features, self.in_features = out_features, in_features
        self.register_buffer("dequant_scale", torch.ones(out_features, dtype=torch.float16))
        self.create_weights()
        if bias:
            self.bias = torch.empty(out_features, dtype=torch.half, device=torch.cuda.current_device())
        else:
            self.register_parameter("bias", None)

    def create_weights(self):
        buffer = torch.empty((self.out_features, self.in_features), dtype=torch.int8)
        self.register_buffer("weight", buffer)

    def apply_weights(self, x, bias):
        raise NotImplementedError

    def forward(self, input_):
        return (self.apply_weights(input_, self.bias), self.bias)


class W8A8OF16LinearDynamicInputScale(W8A8OF16LinearStaticScale):
    def __init__(self, in_features, out_features, bias=True, scale=1.0, params_dtype=None):
        super().__init__(in_features, out_features, bias, scale, params_dtype)
        self.apply_weights = self.apply_weights_bias if bias else self.apply_weights_no_bias

    def apply_weights_bias(self, x, input_scale, output_buffer, bias=None):
        assert x.ndim <= 2, "Not implemented"
        engine.w8a8_gemm_fuse_bias_forward_cuda(
            x, self.weight, self.dequant_scale, input_scale, output_buffer, bias)

    def apply_weights_no_bias(self, x, input_scale, output_buffer, bias=None):
        assert x.ndim <= 2, "Not implemented"
        engine.w8a8_gemm_forward_cuda(x, self.weight, self.dequant_scale, input_scale, output_buffer)

    def forward(self, input_, input_scale, output_buffer):
        self.apply_weights(input_, input_scale, output_buffer, self.bias)

    @classmethod
    def _convert(cls, layers, init_only, step):
        first = layers[0]
        rows = sum(layer.out_features for layer in layers)
        result = cls(first.in_features, rows, bias=first.bias is not None)
        if init_only:
            return result
        fused = len(layers) > 1
        values = torch.cat([p.weight.detach() for p in layers]) if fused else first.weight.detach()
        if step is None:
            step = _step(values, 127)
        if first.bias is not None:
            bias = torch.cat([p.bias for p in layers]) if fused else first.bias
            result.bias = bias.clone().to(torch.half).contiguous().cuda()
        values.div_(step.to(values.device)).round_()
        result.weight.copy_(values.to(torch.int8).contiguous().cuda())
        scales = step.reshape(rows if fused else -1)
        result.dequant_scale.copy_(scales.half().contiguous().cuda())
        return result.cuda()

    @classmethod
    def from_linear(cls, linear, init_only=False, s1_scale=None, fc1=False):
        return cls._convert((linear,), init_only, s1_scale)

    @classmethod
    def from_qkv(cls, q, k, v, init_only=False, s1_scale=None):
        return cls._convert((q, k, v), init_only, s1_scale)


class FakeW8A8Linear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, wbit=8):
        super().__init__()
        def parameter(*shape):
            return nn.Parameter(torch.empty(shape, dtype=torch.float16))
        self.weight = parameter(out_features, in_features)
        self.bias = parameter(1, out_features) if bias else None
        self.wbit, self.maxv = wbit, (1 << (wbit - 1)) - 1

    def forward(self, input):
        input.view(-1, input.size(-1))
        step = _step(input, self.maxv)
        values = input.div_(step).round_().mul_(step)
        return nn.functional.linear(values, self.weight, self.bias)

    @classmethod
    def from_linear(cls, linear, wbit=8):
        result = cls(linear.in_features, linear.out_features, linear.bias is not None, wbit)
        values = linear.weight.detach()
        step = _step(values, result.maxv)
        result.weight.copy_((values / step).round() * step)
        if result.bias is not None:
            result.bias.copy_(linear.bias.detach().view_as(result.bias))
        torch.cuda.empty_cache()
        return result


def fake_quant(model, wbit=8):
    total = sum(1 for _ in model.named_modules())
    for path, layer in tqdm(model.named_modules(), total=total, desc="Fake quantizing"):
        if isinstance(layer, nn.Linear):
            replacement = FakeW8A8Linear.from_linear(layer, wbit)
            torch.cuda.empty_cache()
            set_op_by_name(model, path, replacement)
