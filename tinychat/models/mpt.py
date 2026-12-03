# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: GPL-3.0-only

import torch
from torch import nn
from torch.nn import functional as F
from tinychat.utils import constants
from .attention import CachedAttention, causal_mask, dense_attention


def gen_slopes(n_heads, alibi_bias_max=8):
    count = 1 << (n_heads-1).bit_length()
    slopes = 2 ** (-torch.arange(1, count+1, dtype=torch.float32) * (alibi_bias_max/count))
    if count != n_heads:
        slopes = torch.cat((slopes[1::2], slopes[::2]))[:n_heads]
    return slopes.view(1, -1, 1, 1)


def build_alibi_bias(n_heads, seq_len, full=False, alibi_bias_max=8, dtype=torch.float32):
    positions = torch.arange(1-seq_len, 1, dtype=torch.int32)
    offsets = -(positions[:, None] - positions).abs() if full else positions
    slopes = gen_slopes(n_heads, alibi_bias_max)
    return slopes.flatten().to(dtype), (slopes*offsets).to(dtype)


class LPLayerNorm(nn.LayerNorm):
    def forward(self, x):
        def cast(value):
            if value is None or not torch.is_autocast_enabled():
                return value
            if x.is_cuda:
                return value.to(torch.get_autocast_gpu_dtype())
            if x.device.type == "cpu":
                return value.to(torch.get_autocast_cpu_dtype())
            raise NotImplementedError
        args = cast(x), self.normalized_shape, cast(self.weight), cast(self.bias), self.eps
        with torch.autocast(x.device.type, enabled=False):
            return F.layer_norm(*args)


class SharedEmbedding(nn.Embedding):
    def forward(self, input, unembed=False):
        return F.linear(input, self.weight) if unembed else super().forward(input)


class MPTAttentionFused(CachedAttention):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.n_local_heads, self.head_dim = args.n_heads, args.d_model//args.n_heads
        args.max_seq_len = min(constants.max_seq_len, args.max_seq_len)
        width = self.n_local_heads*self.head_dim
        self.Wqkv, self.out_proj = nn.Linear(args.d_model, 3*width, False), nn.Linear(width, args.d_model, False)
        self.allocate(args.n_heads, args.max_seq_len, "cuda")
        self.alibi_slopes, self.alibi_bias = (v.to("cuda:0") for v in build_alibi_bias(args.n_heads, args.max_seq_len))

    def forward(self, x, start_pos, mask):
        q, k, v = self.Wqkv(x).unflatten(-1, (3, self.n_local_heads, self.head_dim)).unbind(2)
        if x.size(1) == 1:
            ctx = self.decode(q, k, v, start_pos, 0, 10000, 1., self.alibi_slopes.float())
        else:
            self.save_kv(k, v, start_pos)
            ctx = dense_attention(q, k, v, mask, self.alibi_bias[..., :x.size(1)])
        return self.out_proj(ctx.flatten(2))


class MPTMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up_proj, self.down_proj = nn.Linear(dim, dim*4, False), nn.Linear(dim*4, dim, False)
        self.down_proj._is_residual = True
        self.act = nn.GELU()

    def forward(self, x):
        return self.down_proj(self.act(self.up_proj(x)))


class MPTBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn, self.ffn = MPTAttentionFused(cfg), MPTMLP(cfg.d_model)
        self.norm_1, self.norm_2 = (LPLayerNorm(cfg.d_model, eps=1e-6) for _ in range(2))

    def forward(self, x, start_pos, mask):
        x = x + self.attn(self.norm_1(x), start_pos, mask)
        return self.ffn(self.norm_2(x)) + x


class MPTBody(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.wte = SharedEmbedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(MPTBlock(cfg) for _ in range(cfg.n_layers))
        self.norm_f = LPLayerNorm(cfg.d_model, eps=1e-6)

    def forward(self, tokens, start_pos):
        x = self.wte(tokens)
        mask = causal_mask(x, start_pos)
        for block in self.blocks:
            x = block(x, start_pos, mask)
        return self.norm_f(x)


class MPTForCausalLM(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.config, self.transformer = params, MPTBody(params)
        if params.no_bias:
            for layer in self.modules():
                if isinstance(getattr(layer, "bias", None), nn.Parameter):
                    layer.bias = None

    @torch.inference_mode()
    def forward(self, tokens, start_pos, chunk_prefilling=False, quant=True):
        encoded = self.transformer(tokens, start_pos)
        return self.transformer.wte(encoded, unembed=True).float()
