import gc
import torch
from torch import nn
from torch.nn import functional as F
from tinychat.models.attention import RotaryAttention


class QuantLlamaRotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()
        self.dim, self.base, self.max_position_embeddings = dim, base, max_position_embeddings
        freq = base ** (-torch.arange(0, dim, 2, device=device, dtype=torch.float32)/dim)
        self.register_buffer("inv_freq", freq)
        self._set_cos_sin_cache(max_position_embeddings, freq.device, freq.dtype)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        phase = torch.outer(torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype), self.inv_freq)
        self.register_buffer("cos_sin_cache", torch.cat([phase.cos(), phase.sin()], -1).half(), persistent=False)

    def forward(self, query, key, positions):
        from awq_inference_engine import rotary_embedding_neox
        q, k = query.contiguous(), key.contiguous()
        rotary_embedding_neox(positions, q, k, self.dim, self.cos_sin_cache)
        return q, k


class QuantLlamaAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, qkv_proj, o_proj, dev):
        super().__init__()
        self.hidden_size, self.num_heads = hidden_size, num_heads
        self.head_dim, extra = divmod(hidden_size, num_heads)
        if extra:
            raise ValueError(f"hidden_size must be divisible by num_heads (got `hidden_size`: {hidden_size} and `num_heads`: {num_heads}).")
        self.qkv_proj, self.o_proj = qkv_proj, o_proj
        self.rotary_emb = QuantLlamaRotaryEmbedding(self.head_dim, device=dev)

    def forward(self, hidden_states, past_key_value=None, attention_mask=None, position_ids=None,
                output_attentions=False, use_cache=False):
        vectors = self.qkv_proj(hidden_states).unflatten(-1, (3, self.num_heads, self.head_dim))
        q, k, v = vectors.split(1, 2)
        q, k = self.rotary_emb(q, k, position_ids)
        q, k, v = [s.squeeze(2).transpose(1, 2) for s in (q, k, v)]
        v = v.to("cuda:0")
        if past_key_value is not None:
            k, v = [torch.cat((prev, cur), 2) for prev, cur in zip(past_key_value, (k, v))]
        if use_cache:
            q, k, v = [s.contiguous() for s in (q, k, v)]
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=past_key_value is None)
        return self.o_proj(ctx.transpose(1, 2).flatten(2)), None, (k, v) if use_cache else None


class QuantLlamaAttentionFused(RotaryAttention):
    flash = False

    def __init__(self, hidden_size, num_heads, kv_max_seq_len, qkv_layer, o_proj, dev, args):
        super().__init__()
        scale = args.rope_scaling or 1.
        self.configure(args, dev, kv_max_seq_len, scale.get("factor", 1.) if isinstance(scale, dict) else scale,
                       packed=not self.flash or kv_max_seq_len <= 8192)
        self.qkv_proj, self.o_proj = qkv_layer, o_proj

    def forward(self, x, start_pos, freqs, mask, chunk_prefilling=False):
        packed = self.qkv_proj(x).unflatten(-1, (-1, self.head_dim))
        q, k, v = packed.split((self.num_heads, self.num_key_value_heads, self.num_key_value_heads), 2)
        return self.attend(q, k, v, start_pos, freqs, mask, chunk_prefilling, fused=True, flash=self.flash)


class QuantLlamaAttentionFusedFlash(QuantLlamaAttentionFused):
    flash = True


def make_quant_attn(model, dev, flash_attn=True):
    from awq.quantize.qmodule import WQLinear
    model.cpu()
    for path, attn in model.named_modules():
        kind = type(attn).__name__
        if kind not in {"Qwen2AttentionFused", "LlamaAttentionFused", "LlamaAttention"}:
            continue
        layers = attn.q_proj, attn.k_proj, attn.v_proj
        first = layers[0]
        has_bias = first.bias is not None
        proj = WQLinear(first.w_bit, first.group_size, first.in_features, sum(l.out_features for l in layers),
                        has_bias, first.qweight.device)
        for field, axis in (("qweight", 0), ("scales", 1), ("scaled_zeros", 1)):
            setattr(proj, field, torch.cat([getattr(l, field) for l in layers], axis).contiguous())
        proj.bias = torch.cat([l.bias for l in layers]) if has_bias else None
        proj.split_k_iters = first.split_k_iters
        if kind == "LlamaAttention":
            merged = QuantLlamaAttention(attn.hidden_size, attn.num_heads, proj, attn.o_proj, dev)
        else:
            cls = QuantLlamaAttentionFusedFlash if flash_attn else QuantLlamaAttentionFused
            merged = cls(attn.args.hidden_size, attn.args.num_attention_heads, attn.kv_max_seq_len,
                         proj, attn.o_proj, dev, attn.args)
        parent, _, child = path.rpartition(".")
        setattr(model.get_submodule(parent), child, merged)
        gc.collect()
        torch.cuda.empty_cache()
    model.to(dev)
