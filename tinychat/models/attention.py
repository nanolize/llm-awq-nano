import math
import torch
from torch import nn
from tinychat.utils import constants


def angles(dim, end, theta, device=None, scale=1.):
    rates = (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)).reciprocal()
    times = torch.arange(end, device=device, dtype=rates.dtype) * scale
    return torch.outer(times, rates)


def apply_rotary_emb(xq, xk, freqs_cis):
    if freqs_cis.is_complex():
        factors = freqs_cis
    else:
        phase = freqs_cis[..., :xq.size(-1)//2]
        factors = torch.polar(torch.ones_like(phase), phase)
    factors = factors.reshape(1, xq.size(1), 1, -1)
    def rotate(t):
        real, imag = t.float().chunk(2, dim=-1)
        z = torch.complex(real, imag) * factors
        return torch.cat([z.real, z.imag], -1).to(t.dtype)
    return rotate(xq), rotate(xk)


def causal_mask(x, start_pos=0, history=False):
    length = x.size(1)
    if length == 1:
        return None
    prefix = start_pos if history else 0
    mask = x.new_full((length, length + prefix), -torch.inf).triu(start_pos + 1)
    return mask[None, None]


def dense_attention(q, k, v, mask=None, bias=None):
    scores = (q.transpose(1, 2) @ k.permute(0, 2, 3, 1)) / math.sqrt(q.size(-1))
    if bias is not None:
        scores += bias
    if mask is not None:
        scores = scores + mask
    prob = scores.softmax(dim=-1, dtype=torch.float32).to(q.dtype)
    return (prob @ v.transpose(1, 2)).transpose(1, 2)


class CachedAttention(nn.Module):
    def allocate(self, kv_heads, capacity, device, packed=True):
        batch = constants.max_batch_size
        dim = self.head_dim
        opts = dict(device=device, dtype=torch.float16)
        if packed:
            self.cache_k = torch.zeros(batch, kv_heads, dim//8, capacity, 8, **opts)
            self.cache_v = torch.zeros(batch, kv_heads, capacity, dim, **opts)
        else:
            self.cache_k = torch.zeros(batch, capacity, kv_heads, dim, **opts)
            self.cache_v = torch.zeros_like(self.cache_k)

    def save_kv(self, k, v, start, read_history=False):
        self.cache_k, self.cache_v = self.cache_k.to(k), self.cache_v.to(k)
        batch, length = k.shape[:2]
        end = start + length
        if self.cache_k.ndim == 4:
            self.cache_k[:batch, start:end] = k
            self.cache_v[:batch, start:end] = v
            return self.cache_k[:batch, :end], self.cache_v[:batch, :end]
        # The single-token kernel consumes keys in contiguous groups of eight channels.
        self.cache_k[:batch, :, :, start:end] = k.unflatten(-1, (-1, 8)).permute(0, 2, 3, 1, 4)
        self.cache_v[:batch, :, start:end] = v.transpose(1, 2)
        if read_history:
            k = self.cache_k[:batch, :, :, :end].permute(0, 3, 1, 2, 4).flatten(-2).contiguous()
            v = self.cache_v[:batch, :, :end].transpose(1, 2).contiguous()
        return k, v

    def decode(self, q, k, v, position, dim, theta, scale, slopes=None):
        import awq_inference_engine as ops
        result = ops.single_query_attention(q[:, 0], k[:, 0], v[:, 0], self.cache_k, self.cache_v,
                                            None, slopes, position, dim, theta, scale, True)
        return result.unsqueeze(1)


class RotaryAttention(CachedAttention):
    def configure(self, config, device, capacity, scale, packed=True):
        self.args = config
        self.hidden_size = config.hidden_size
        self.num_heads = self.n_local_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta, self.rope_scaling = config.rope_theta, scale
        self.kv_max_seq_len = capacity
        self.allocate(self.num_key_value_heads, capacity, device, packed)

    def attend(self, q, k, v, start, freqs, mask, history, fused=False, flash=True):
        if q.size(1) == 1 and self.cache_k.ndim == 5:
            result = self.decode(q, k, v, start, self.head_dim, self.rope_theta, self.rope_scaling)
        else:
            if fused:
                from awq_inference_engine import fused_rope_with_pos_forward_func as rope
                q, k = rope(q, freqs, True), rope(k, freqs, True)
            else:
                q, k = apply_rotary_emb(q, k, freqs)
            k, v = self.save_kv(k, v, start, history)
            if flash:
                from flash_attn import flash_attn_func
                result = flash_attn_func(q=q, k=k, v=v, causal=True)
            else:
                groups = self.num_key_value_groups
                result = dense_attention(q, k.repeat_interleave(groups, 2), v.repeat_interleave(groups, 2), mask)
        return self.o_proj(result.reshape(*q.shape[:2], -1))

    def project(self, config, qwen):
        scale = config.rope_scaling
        if isinstance(scale, dict):
            scale = scale.get("factor", 1.) if qwen else 1. / scale["factor"]
        self.configure(config, "cuda", min(constants.max_seq_len, config.max_position_embeddings),
                       1. if scale is None else scale)
        widths = (self.num_heads, self.num_key_value_heads, self.num_key_value_heads)
        for name, heads in zip(("q_proj", "k_proj", "v_proj"), widths):
            setattr(self, name, nn.Linear(self.hidden_size, heads*self.head_dim, bias=qwen))
        self.o_proj = nn.Linear(self.num_heads*self.head_dim, self.hidden_size, bias=False)

    def projected_attention(self, x, start, freqs, mask, history):
        q, k, v = (proj(x).unflatten(-1, (-1, self.head_dim)) for proj in (self.q_proj, self.k_proj, self.v_proj))
        return self.attend(q, k, v, start, freqs, mask, history)
