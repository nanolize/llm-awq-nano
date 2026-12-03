import torch
from torch import nn
from transformers.activations import GELUActivation
from transformers.models.bloom.modeling_bloom import BloomBlock, BloomGelu
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm
from transformers.models.opt.modeling_opt import OPTDecoderLayer
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm

from awq.utils.module import get_op_by_name, get_op_name, set_op_by_name
from .qmodule import ScaledActivation
from .quantizer import pseudo_quantize_tensor

_GELU = (nn.GELU, BloomGelu, GELUActivation)


def _first(result):
    return result[0] if isinstance(result, tuple) else result


def _fit(target, projections, examples, kwargs, bits, config):
    samples = examples.to(next(target.parameters()).device)
    reference = _first(target(samples, **kwargs))
    magnitudes = samples.abs().view(-1, samples.shape[-1]).mean(0)
    state = {key: tensor.cpu() for key, tensor in target.state_dict().items()}
    losses, best, smallest = [], None, float("inf")
    for index in range(20):
        scale = magnitudes.pow(index / 20).clamp_min(1e-4)
        scale = scale / (scale.amax() * scale.amin()).sqrt()
        for layer in projections:
            weights = layer.weight.data.mul_(scale.to(layer.weight.device))
            if bits is not None:
                weights = pseudo_quantize_tensor(weights, bits, **config)
            layer.weight.data = weights / scale
        delta = reference - _first(target(samples, **kwargs))
        mse = delta.float().square().mean().item()
        losses.append(mse)
        if mse < smallest:
            best, smallest = scale, mse
        target.load_state_dict(state)
    if best is None:
        print(losses)
        raise Exception
    assert not best.isnan().any(), best
    return best.detach().cpu()


@torch.no_grad()
def auto_scale_block(module, module_kwargs, w_bit, q_config, input_feat):
    module_kwargs.pop("use_cache", None)
    output = []
    def fit(before, *projections, inspect=None, feature=None, use_kwargs=False):
        path = get_op_name(module, before)
        names = tuple(get_op_name(module, p) for p in projections)
        scale = _fit(projections[0] if inspect is None else inspect, projections,
                     input_feat[feature or names[0]], module_kwargs if use_kwargs else {}, w_bit, q_config)
        output.append((path, names, scale))

    family = str(type(module)).lower()
    if isinstance(module, (OPTDecoderLayer, LlamaDecoderLayer, Qwen2DecoderLayer)):
        attention = module.self_attn
        opt = isinstance(module, OPTDecoderLayer)
        norm = module.self_attn_layer_norm if opt else module.input_layernorm
        fit(norm, attention.q_proj, attention.k_proj, attention.v_proj, inspect=attention, use_kwargs=True)
        out = attention.out_proj if opt else attention.o_proj
        if opt or out.weight.shape == attention.v_proj.weight.shape:
            fit(attention.v_proj, out)
        if opt:
            fit(module.final_layer_norm, module.fc1)
            fit(module.fc1, module.fc2)
        else:
            mlp = module.mlp
            fit(module.post_attention_layernorm, mlp.gate_proj, mlp.up_proj, inspect=mlp)
            fit(mlp.up_proj, mlp.down_proj)
    elif isinstance(module, BloomBlock) or "neox" in family:
        bloom = isinstance(module, BloomBlock)
        mlp = module.mlp
        attn = module.self_attention if bloom else module.attention
        fit(module.input_layernorm, attn.query_key_value, inspect=module if bloom else attn, use_kwargs=True)
        fit(module.post_attention_layernorm, mlp.dense_h_to_4h, inspect=module if bloom else mlp, use_kwargs=bloom)
        fit(mlp.gelu_impl if bloom else mlp.act, mlp.dense_4h_to_h)
    elif "mpt" in family:
        attn, ffn = module.attn, module.ffn
        fit(module.norm_1, attn.Wqkv, inspect=attn, use_kwargs=True)
        fit(attn.Wqkv, attn.out_proj)
        fit(module.norm_2, ffn.up_proj, inspect=ffn)
        fit(ffn.act, ffn.down_proj)
    elif "falcon" in family:
        if "falcon-7b" in family:
            fit(module.input_layernorm, module.mlp.dense_h_to_4h, module.self_attention.query_key_value,
                inspect=module, feature="self_attention.query_key_value", use_kwargs=True)
        elif "falcon-40b" in family:
            fit(module.ln_attn, module.self_attention.query_key_value, inspect=module, use_kwargs=True)
            fit(module.ln_mlp, module.mlp.dense_h_to_4h, inspect=module, use_kwargs=True)
        else:
            raise NotImplementedError("Unknown Falcon architecture, currently only falcon-7b and falcon-40b are supported")
        fit(module.mlp.act, module.mlp.dense_4h_to_h)
    elif "bigcode" in family:
        fit(module.ln_1, module.attn.c_attn, inspect=module.attn, use_kwargs=True)
        fit(module.ln_2, module.mlp.c_fc, inspect=module.mlp)
        fit(module.mlp.act, module.mlp.c_proj)
    else:
        raise NotImplementedError(f"{type(module)} not supported yet!")
    return output


@torch.no_grad()
def apply_scale(module, scales_list, input_feat_dict=None):
    for path, names, factors in scales_list:
        source = get_op_by_name(module, path).cuda()
        destinations = [get_op_by_name(module, name).cuda() for name in names]
        factors.cuda()
        checked = [source, *destinations]
        if isinstance(source, (nn.LayerNorm, LlamaRMSNorm, Qwen2RMSNorm, nn.Linear)):
            scale = factors.to(source.weight)
            if isinstance(source, nn.Linear):
                assert len(destinations) == 1 and isinstance(destinations[0], nn.Linear)
                source.weight[-len(scale):].div_(scale[:, None])
            else:
                source.weight.div_(scale)
            if getattr(source, "bias", None) is not None:
                source.bias.div_(scale)
            for dest in destinations:
                dest.weight.mul_(scale.reshape(1, -1))
        elif isinstance(source, _GELU + (nn.SiLU,)):
            set_op_by_name(module, path, ScaledActivation(source, factors))
            dest = destinations[0]
            assert isinstance(source, _GELU) and isinstance(dest, nn.Linear)
            dest.weight.mul_(factors.to(dest.weight).reshape(1, -1))
            checked = [dest]
        else:
            raise NotImplementedError(f"prev_op {type(source)} not supported yet!")
        for layer in checked:
            for parameter in layer.parameters():
                assert not parameter.isnan().any()
        if input_feat_dict is not None:
            for name in names:
                cache = input_feat_dict[name]
                cache.div_(factors.to(cache).view(1, -1))
        for layer in (source, *destinations):
            layer.cpu()
        factors.cpu()
