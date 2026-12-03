import torch
from torch import nn
from tinychat.models.internvl.internvit import FlashAttention, InternVisionEncoder
from .fused_siglipdecoder import RMSNormGeneral


class Int8VisionBlock(nn.Module):
    def __init__(self, module, config):
        super().__init__()
        from awq.quantize import W8A8OF16LinearDynamicInputScale as Linear
        attn, mlp = module.attn, module.mlp
        self.attn, self.mlp = nn.Module(), nn.Module()
        self.attn.qkv, self.attn.proj = (Linear.from_linear(l) for l in (attn.qkv, attn.proj))
        self.mlp.fc1, self.mlp.fc2 = (Linear.from_linear(l) for l in (mlp.fc1, mlp.fc2))
        self.hidden, self.inner, self.heads = config.hidden_size, config.intermediate_size, attn.num_heads
        self.norm1, self.norm2 = (RMSNormGeneral(src.weight, src.bias, src.eps) for src in (module.norm1, module.norm2))
        self.ls1, self.ls2 = module.ls1, module.ls2
        self.qk_normalization = attn.qk_normalization
        if self.qk_normalization:
            self.attn.q_norm, self.attn.k_norm = (RMSNormGeneral(src.weight, src.bias, src.eps) for src in (attn.q_norm, attn.k_norm))
        self.flash = FlashAttention(attention_dropout=config.attention_dropout) if config.use_flash_attn else None

    def forward(self, hidden_states):
        from awq_inference_engine import invoke_quant, gelu_and_quant
        b, n, h = hidden_states.shape
        def allocate(width, dtype=torch.float16):
            return torch.empty(b*n, width, device=hidden_states.device, dtype=dtype)
        quant = allocate(h, torch.int8)
        scale = allocate(1).flatten()
        self.norm1(hidden_states, quant, scale)
        packed = allocate(3*h)
        self.attn.qkv(quant, scale, packed)
        packed = packed.view(b, n, 3, self.heads, -1)
        if self.qk_normalization:
            q, k, v = packed.unbind(2)
            def normalize(src, norm):
                norm(src.flatten(2).contiguous(), quant, scale)
                return (quant*scale[:, None]).reshape_as(src)
            packed = torch.stack((normalize(q, self.attn.q_norm), normalize(k, self.attn.k_norm), v), 2)
        if self.flash is None:
            q, k, v = packed.permute(2, 0, 3, 1, 4).unbind()
            ctx = nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        else:
            ctx = self.flash(packed)[0]
        invoke_quant(quant, ctx.reshape(b*n, h), scale)
        out = allocate(h)
        self.attn.proj(quant, scale, out)
        x = hidden_states + out.view_as(hidden_states)*self.ls1
        self.norm2(x, quant, scale)
        expanded = allocate(self.inner)
        self.mlp.fc1(quant, scale, expanded)
        activated = allocate(self.inner, torch.int8)
        gelu_and_quant(activated, expanded, scale, torch.empty_like(expanded).flatten())
        self.mlp.fc2(activated, scale, out)
        return x + out.view_as(x)*self.ls2


class QuantInternVisionEncoder(InternVisionEncoder):
    def __init__(self, module, bsz=64, seqlen=1024):
        nn.Module.__init__(self)
        self.config, self.bsz, self.seqlen = module.config, bsz, seqlen
        self.layers = nn.ModuleList(Int8VisionBlock(layer, module.config) for layer in module.layers)
        self.gradient_checkpointing = True

    def forward(self, inputs_embeds, attention_mask=None, output_attentions=None, output_hidden_states=None, return_dict=None):
        return super().forward(inputs_embeds, output_hidden_states, return_dict)
