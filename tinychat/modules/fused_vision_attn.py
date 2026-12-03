import gc
import torch
from torch import nn


class CLIPAttentionFused(nn.Module):
    def __init__(self, hidden_size, num_heads, qkv_proj, out_proj, dev, attention_dropout=0.):
        super().__init__()
        self.num_heads, self.embed_dim = num_heads, hidden_size
        if hidden_size % num_heads:
            raise ValueError(f"hidden_size must be divisible by num_heads (got `hidden_size`: {hidden_size} and `num_heads`: {num_heads}).")
        self.head_dim, self.dropout = hidden_size//num_heads, attention_dropout
        self.scale = self.head_dim**-.5
        self.qkv_proj, self.out_proj = qkv_proj, out_proj

    def forward(self, hidden_states, attention_mask=None, causal_attention_mask=None, output_attentions=False):
        b, n, h = hidden_states.shape
        packed = self.qkv_proj(hidden_states).view(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind()
        weights = (q*self.scale) @ k.transpose(-1, -2)
        expected = (b, 1, n, n)
        for mask in (causal_attention_mask, attention_mask):
            if mask is not None:
                if mask.shape != expected:
                    raise ValueError(f"Attention mask should be of size {expected}, but is {mask.size()}")
                weights = weights + mask
        weights = weights.softmax(-1)
        context = nn.functional.dropout(weights, self.dropout, self.training) @ v
        return self.out_proj(context.transpose(1, 2).reshape(b, n, h)), weights if output_attentions else None


def make_fused_vision_attn(model, dev):
    model.cpu()
    for path, layer in model.named_modules():
        if type(layer).__name__ != "CLIPAttention":
            continue
        parts = [layer.q_proj, layer.k_proj, layer.v_proj]
        first = parts[0]
        packed = nn.Linear(first.in_features, sum(x.out_features for x in parts), first.bias is not None,
                           device=first.weight.device)
        packed.weight.data = torch.cat([x.weight for x in parts])
        if packed.bias is not None:
            packed.bias.data = torch.cat([x.bias for x in parts])
        parent, _, child = path.rpartition(".")
        merged = CLIPAttentionFused(layer.embed_dim, layer.num_heads, packed, layer.out_proj, dev)
        setattr(model.get_submodule(parent), child, merged)
        gc.collect()
        torch.cuda.empty_cache()
    model.to(dev)
