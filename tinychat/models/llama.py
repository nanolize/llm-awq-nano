# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: GPL-3.0-only

import torch
from torch import nn
from torch.nn import functional as F
from .attention import angles, apply_rotary_emb, causal_mask, RotaryAttention


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps

    def forward(self, x):
        import awq_inference_engine as ops
        result = torch.empty_like(x)
        ops.layernorm_forward_cuda(x, self.weight, result, self.eps)
        return result


def precompute_freqs_cis(dim, end, theta=10000., scale=1.):
    phase = angles(dim, end, theta, scale=scale)[:, :dim//2]
    return torch.polar(torch.ones_like(phase), phase)


def precompute_freqs(dim, end, theta=10000., scale=1., device=None):
    phase = angles(dim, end, theta, device)
    return phase.repeat(1, 2)[:, None, None]


class LlamaAttentionFused(RotaryAttention):
    def __init__(self, args):
        super().__init__()
        self.project(args, False)
        from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
        self.rotary_emb = LlamaRotaryEmbedding(self.head_dim, device="cuda:0", max_position_embeddings=2048)

    def forward(self, x, start_pos, freqs_cis, mask, chunk_prefilling):
        return self.projected_attention(x, start_pos, freqs_cis, mask, chunk_prefilling)


class LlamaMLP(nn.Module):
    def __init__(self, args):
        super().__init__()
        h, m = args.hidden_size, args.intermediate_size
        self.hidden_size, self.intermediate_size = h, m
        self.gate_proj, self.up_proj = (nn.Linear(h, m, bias=False) for _ in range(2))
        self.down_proj = nn.Linear(m, h, bias=False)
        self.act_fn = F.silu

    def forward(self, x):
        gate = self.act_fn(self.gate_proj(x))
        return self.down_proj(gate * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, layer_id, args):
        super().__init__()
        self.n_heads, self.dim, self.layer_id = args.num_attention_heads, args.hidden_size, layer_id
        self.head_dim = self.dim // self.n_heads
        self.self_attn = LlamaAttentionFused(args)
        self.mlp = LlamaMLP(args)
        self.input_layernorm, self.post_attention_layernorm = (
            RMSNorm(self.dim, args.rms_norm_eps) for _ in range(2))

    def forward(self, x, start_pos, freqs_cis, mask, chunk_prefilling=False):
        attended = self.self_attn(self.input_layernorm(x), start_pos, freqs_cis, mask, chunk_prefilling)
        hidden = x + attended
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class Transformer(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.build(params, None, lambda i: TransformerBlock(i, params))

    def build(self, cfg, padding, block):
        self.params, self.vocab_size, self.n_layers = cfg, cfg.vocab_size, cfg.num_hidden_layers
        self.embed_tokens = nn.Embedding(self.vocab_size, cfg.hidden_size, padding_idx=padding)
        self.layers = nn.ModuleList(block(i) for i in range(self.n_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        args = (cfg.hidden_size//cfg.num_attention_heads, 2*cfg.max_position_embeddings, cfg.rope_theta)
        self.freqs = precompute_freqs(*args)
        self.freqs_cis = precompute_freqs_cis(*args, scale=1. / cfg.rope_scaling["factor"] if cfg.rope_scaling else 1.)

    def run_layers(self, x, position, history, complex_rotary):
        key = "freqs_cis" if complex_rotary else "freqs"
        table = getattr(self, key).to(x.device)
        setattr(self, key, table)
        phase = table[position:position+x.size(1)]
        mask = causal_mask(x, position if history else 0, history)
        for decoder in self.layers:
            x = decoder(x, position, phase, mask, history)
        return self.norm(x[:, -1:])

    @torch.inference_mode()
    def forward(self, tokens, start_pos, inputs_embeds=None, chunk_prefilling=False):
        x = self.embed_tokens(tokens) if tokens is not None else inputs_embeds
        return self.run_layers(x, start_pos, chunk_prefilling, False)

    @torch.inference_mode()
    def forwardfp16(self, tokens, start_pos, inputs_embeds=None, chunk_prefilling=False):
        x = self.embed_tokens(tokens) if tokens is not None else inputs_embeds
        return self.run_layers(x, start_pos, chunk_prefilling, True)


class LlamaForCausalLM(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.config, self.model = params, Transformer(params)
        self.lm_head = nn.Linear(params.hidden_size, params.vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    @torch.inference_mode()
    def forward(self, tokens, start_pos, inputs_embeds=None, chunk_prefilling=False, quant=True):
        decode = self.model if quant else self.model.forwardfp16
        return self.lm_head(decode(tokens, start_pos, inputs_embeds, chunk_prefilling)).float()
