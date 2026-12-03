import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from timm.layers import DropPath
from transformers import PreTrainedModel
from transformers.activations import ACT2FN
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling
from transformers.utils import logging
from .configuration_internvl import InternVisionConfig

logger = logging.get_logger(__name__)
try:
    from flash_attn.bert_padding import pad_input, unpad_input
    from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func as flash_packed
    has_flash_attn = True
except Exception:
    has_flash_attn = False
    print("FlashAttention2 is not installed.")


class FlashAttention(nn.Module):
    def __init__(self, softmax_scale=None, attention_dropout=0., device=None, dtype=None):
        super().__init__()
        self.softmax_scale, self.dropout_p = softmax_scale, attention_dropout

    def forward(self, qkv, key_padding_mask=None, causal=False, cu_seqlens=None, max_s=None, need_weights=False):
        assert not need_weights and qkv.is_cuda and qkv.dtype in (torch.float16, torch.bfloat16)
        batched = cu_seqlens is None
        indices = None
        if batched:
            batch, length = qkv.shape[:2]
            if key_padding_mask is None:
                max_s = length
                cu_seqlens = torch.arange(batch+1, device=qkv.device, dtype=torch.int32)*length
                qkv = qkv.flatten(0, 1)
            else:
                rest = qkv.shape[2:]
                flat, indices, cu_seqlens, max_s = unpad_input(qkv.flatten(2), key_padding_mask)
                qkv = flat.view(-1, *rest)
        assert max_s is not None
        ctx = flash_packed(qkv, cu_seqlens, max_s, self.dropout_p if self.training else 0.,
                           softmax_scale=self.softmax_scale, causal=causal)
        if indices is not None:
            ctx = pad_input(ctx.flatten(1), indices, batch, length).unflatten(-1, ctx.shape[-2:])
        elif batched:
            ctx = ctx.unflatten(0, (batch, length))
        return ctx, None


class InternRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight, self.variance_epsilon = nn.Parameter(torch.ones(hidden_size)), eps

    def forward(self, hidden_states):
        x = hidden_states.float()
        inv = (x.square().mean(-1, keepdim=True) + self.variance_epsilon).rsqrt()
        return (x * inv).to(hidden_states.dtype) * self.weight


try:
    from apex.normalization import FusedRMSNorm as InternRMSNorm
    logger.info("Discovered apex.normalization.FusedRMSNorm - will use it instead of InternRMSNorm")
except ImportError:
    pass
except Exception:
    logger.warning("discovered apex but it failed to load, falling back to InternRMSNorm")


def resize_positions(table, old_grid, size):
    grid = table.unflatten(1, (old_grid, old_grid)).permute(0, 3, 1, 2)
    scaled = F.interpolate(grid.float(), size=size, mode="bicubic", align_corners=False)
    return scaled.flatten(2).transpose(1, 2).to(table.dtype)


class InternVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim, self.patch_size, self.image_size = config.hidden_size, config.patch_size, config.image_size
        self.num_patches = (self.image_size // self.patch_size)**2
        self.num_positions = 1 + self.num_patches
        self.class_embedding = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        self.patch_embedding = nn.Conv2d(3, config.hidden_size, self.patch_size, self.patch_size)
        self.position_embedding = nn.Parameter(torch.randn(1, self.num_positions, config.hidden_size))

    def forward(self, pixel_values):
        tiles = self.patch_embedding(pixel_values)
        cls = self.class_embedding.expand(tiles.size(0), -1, -1).to(tiles.dtype)
        pos = self.position_embedding
        spatial = resize_positions(pos[:, 1:], self.image_size//self.patch_size, tiles.shape[-2:])
        return torch.cat((cls, tiles.flatten(2).transpose(1, 2)), 1) + torch.cat((pos[:, :1], spatial), 1).to(cls.dtype)


class InternAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        h, n = config.hidden_size, config.num_attention_heads
        self.config, self.embed_dim, self.num_heads, self.head_dim = config, h, n, h//n
        if h % n:
            raise ValueError(f"embed_dim must be divisible by num_heads (got `embed_dim`: {h} and `num_heads`: {n}).")
        self.scale = self.head_dim ** -.5
        self.use_flash_attn = has_flash_attn and config.use_flash_attn
        if self.use_flash_attn:
            self.inner_attn = FlashAttention(attention_dropout=config.attention_dropout)
        elif config.use_flash_attn:
            print("Warning: Flash Attention is not available, use_flash_attn is set to False.")
        self.qkv = nn.Linear(h, 3*h, bias=config.qkv_bias)
        self.qk_normalization = config.qk_normalization
        if self.qk_normalization:
            self.q_norm, self.k_norm = (InternRMSNorm(h, eps=config.layer_norm_eps) for _ in range(2))
        self.proj = nn.Linear(h, h)
        self.proj_drop, self.attn_drop = nn.Dropout(config.dropout), nn.Dropout(config.attention_dropout)

    def forward(self, hidden_states):
        packed = self.qkv(hidden_states).unflatten(-1, (3, self.num_heads, self.head_dim))
        q, k, v = packed.unbind(2)
        if self.qk_normalization:
            q = self.q_norm(q.flatten(2)).reshape_as(q)
            k = self.k_norm(k.flatten(2)).reshape_as(k)
        if self.use_flash_attn:
            if self.qk_normalization:
                packed = torch.stack((q, k, v), 2)
            ctx = self.inner_attn(packed)[0]
        else:
            scores = (q.transpose(1, 2)*self.scale) @ k.permute(0, 2, 3, 1)
            ctx = (self.attn_drop(scores.softmax(-1)) @ v.transpose(1, 2)).transpose(1, 2)
        return self.proj_drop(self.proj(ctx.flatten(2)))


class InternMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        h, m = config.hidden_size, config.intermediate_size
        self.fc1, self.fc2, self.act = nn.Linear(h, m), nn.Linear(m, h), ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        return self.fc2(self.act(self.fc1(hidden_states)))


class InternVisionEncoderLayer(nn.Module):
    def __init__(self, config, drop_path_rate):
        super().__init__()
        h = config.hidden_size
        self.attn, self.mlp = InternAttention(config), InternMLP(config)
        norm = {"rms_norm": InternRMSNorm, "layer_norm": nn.LayerNorm}[config.norm_type]
        self.norm1, self.norm2 = (norm(h, eps=config.layer_norm_eps) for _ in range(2))
        self.ls1, self.ls2 = (nn.Parameter(torch.full((h,), config.initializer_factor)) for _ in range(2))
        self.drop_path1, self.drop_path2 = (DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity() for _ in range(2))

    def forward(self, hidden_states):
        x = hidden_states
        x = x + self.drop_path1(self.ls1 * self.attn(self.norm1(x).to(x.dtype)))
        return x + self.drop_path2(self.ls2 * self.mlp(self.norm2(x).to(x.dtype)))


class InternVisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config, self.gradient_checkpointing = config, True
        rates = torch.linspace(0, config.drop_path_rate, config.num_hidden_layers).tolist()
        self.layers = nn.ModuleList(InternVisionEncoderLayer(config, r) for r in rates)

    def forward(self, inputs_embeds, output_hidden_states=None, return_dict=None):
        save = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        structured = self.config.use_return_dict if return_dict is None else return_dict
        x, history = inputs_embeds, []
        for layer in self.layers:
            if save:
                history.append(x)
            x = checkpoint(layer, x) if self.training and self.gradient_checkpointing else layer(x)
        states = tuple(history + [x]) if save else None
        out = BaseModelOutput(last_hidden_state=x, hidden_states=states)
        return out if structured else out.to_tuple()


class InternVisionModel(PreTrainedModel):
    config_class = InternVisionConfig
    main_input_name = "pixel_values"
    supports_gradient_checkpointing = _supports_flash_attn_2 = True
    _no_split_modules = ["InternVisionEncoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.embeddings, self.encoder = InternVisionEmbeddings(config), InternVisionEncoder(config)

    def resize_pos_embeddings(self, old_size, new_size, patch_size):
        table = self.embeddings.position_embedding
        resized = resize_positions(table[:, 1:], old_size//patch_size, new_size//patch_size)
        self.embeddings.position_embedding = nn.Parameter(torch.cat((table[:, :1], resized), 1))
        self.embeddings.image_size = new_size
        logger.info(f"Resized position embeddings from {old_size} to {new_size}")

    def get_input_embeddings(self):
        return self.embeddings

    def forward(self, pixel_values=None, output_hidden_states=None, return_dict=None, pixel_embeds=None):
        x = pixel_embeds
        if x is None:
            if pixel_values is None:
                raise ValueError("You have to specify pixel_values or pixel_embeds")
            if pixel_values.ndim != 4:
                raise ValueError(f"wrong pixel_values size: {pixel_values.shape}")
            x = self.embeddings(pixel_values)
        out = self.encoder(inputs_embeds=x, output_hidden_states=output_hidden_states, return_dict=True)
        x = out.last_hidden_state
        result = BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=x[:, 0], hidden_states=out.hidden_states,
                                            attentions=out.attentions)
        return result if (self.config.use_return_dict if return_dict is None else return_dict) else result.to_tuple()
