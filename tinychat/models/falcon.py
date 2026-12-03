# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: GPL-3.0-only

import torch
from torch import nn
from .attention import CachedAttention, causal_mask, dense_attention
from tinychat.utils import constants


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, base=10000):
        super().__init__()
        self.head_dim = head_dim
        rate = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        self.register_buffer("inv_freq", rate, persistent=False)
        self.seq_len_cached = None
        self.sin_cached = self.cos_cached = None

    def cos_sin(self, seq_len, device="cuda", dtype=torch.bfloat16):
        if seq_len != self.seq_len_cached:
            self.seq_len_cached = seq_len
            phase = torch.outer(torch.arange(seq_len).to(self.inv_freq), self.inv_freq).repeat(1, 2)[None].to(device)
            self.cos_cached, self.sin_cached = phase.float().cos().to(dtype), phase.float().sin().to(dtype)
        return self.cos_cached, self.sin_cached

    def forward(self, _q, _k):
        cos, sin = self.cos_sin(_q.size(1), _q.device, _q.dtype)
        def rotate(v):
            v = v.transpose(1, 2).reshape(-1, v.size(1), self.head_dim)
            first, last = v.chunk(2, dim=-1)
            return cos*v + sin*torch.cat((-last, first), -1)
        return rotate(_q), rotate(_k)


class FalconAttentionFused(CachedAttention):
    def __init__(self, args):
        super().__init__()
        h = args.hidden_size
        self.args, self.n_local_heads, self.head_dim = args, args.n_head, h//args.n_head
        self.query_key_value = nn.Linear(h, (2+args.n_head)*self.head_dim, bias=False)
        self.dense = nn.Linear(args.n_head*self.head_dim, h, bias=False)
        self.allocate(1, constants.max_seq_len, "cuda")
        self.rotary_emb = RotaryEmbedding(self.head_dim)
        self.rope_theta = args.rope_theta
        self.rope_scaling = 1./args.rope_scaling["factor"] if args.rope_scaling else 1.

    def forward(self, x, start_pos, mask):
        batch, length = x.shape[:2]
        q, k, v = self.query_key_value(x).unflatten(-1, (-1, self.head_dim)).split((self.n_local_heads, 1, 1), 2)
        if length == 1:
            ctx = self.decode(q, k, v, start_pos, self.head_dim, self.rope_theta, self.rope_scaling)
        else:
            q, k = [t.view(batch, -1, length, self.head_dim).transpose(1, 2) for t in self.rotary_emb(q, k)]
            self.save_kv(k, v, start_pos)
            ctx = dense_attention(q, k, v, mask)
        return self.dense(ctx.flatten(2))


class FalconMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dense_h_to_4h, self.dense_4h_to_h = nn.Linear(dim, 4*dim, False), nn.Linear(4*dim, dim, False)
        self.act = nn.GELU()

    def forward(self, x):
        return self.dense_4h_to_h(self.act(self.dense_h_to_4h(x)))


class FalconBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_epsilon)
        self.self_attention, self.mlp = FalconAttentionFused(cfg), FalconMLP(cfg.hidden_size)

    def forward(self, x, position, mask):
        normal = self.input_layernorm(x)
        return x + self.self_attention(normal, position, mask) + self.mlp(normal)


class FalconBody(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.h = nn.ModuleList(FalconBlock(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_epsilon)

    def forward(self, tokens, start_pos):
        x = self.word_embeddings(tokens)
        mask = causal_mask(x, start_pos)
        for block in self.h:
            x = block(x, start_pos, mask)
        return self.ln_f(x)


class FalconForCausalLM(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.config, self.transformer = params, FalconBody(params)
        self.lm_head = nn.Linear(params.hidden_size, params.vocab_size, False)

    @torch.inference_mode()
    def forward(self, tokens, start_pos, chunk_prefilling=False, quant=True):
        return self.lm_head(self.transformer(tokens, start_pos)).float()
