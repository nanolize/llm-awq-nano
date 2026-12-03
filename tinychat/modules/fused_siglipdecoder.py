import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutput
from tinychat.utils.input_metadata import ActivationBuffer


class RMSNormGeneral(nn.Module):
    def __init__(self, weight, bias, eps=1e-6, use_per_token_quant=True):
        super().__init__()
        self.weight, self.bias = (nn.Parameter(t.detach(), requires_grad=False) for t in (weight, bias))
        self.variance_epsilon, self.use_per_token_quant = eps, use_per_token_quant

    def forward(self, x, quantized_hidden_states_buffer, quantized_scale_buffer, quantized_sum_buffer=None):
        from awq_inference_engine import rms_norm_general
        rms_norm_general(quantized_hidden_states_buffer, x, self.weight, self.bias, quantized_scale_buffer,
                         self.variance_epsilon, self.use_per_token_quant)


class SiglipInt8Block(nn.Module):
    def __init__(self, layer):
        super().__init__()
        from awq.quantize import W8A8OF16LinearDynamicInputScale as Linear
        attn = layer.self_attn
        self.heads = attn.num_heads
        self.qkv = Linear.from_qkv(attn.q_proj, attn.k_proj, attn.v_proj, init_only=False)
        self.proj = Linear.from_linear(attn.out_proj, init_only=False)
        self.fc1 = Linear.from_linear(layer.mlp.fc1, init_only=False, fc1=False)
        self.fc2 = Linear.from_linear(layer.mlp.fc2, init_only=False)
        self.norm1, self.norm2 = (RMSNormGeneral(src.weight, src.bias, src.eps).cuda()
                                  for src in (layer.layer_norm1, layer.layer_norm2))

    def forward(self, x, buf, batch, length):
        from flash_attn import flash_attn_func
        from awq_inference_engine import invoke_quant, gelu_and_quant
        hidden = x.reshape(batch*length, -1)
        quant, scale = buf.quantized_hidden_states_buffer, buf.quantized_scale_buffer
        self.norm1(hidden, quant, scale)
        self.qkv(quant, scale, buf.qkv_proj_act_buffer)
        packed = buf.qkv_proj_act_buffer.reshape(batch, length, 3, self.heads, -1)
        ctx = flash_attn_func(*packed.unbind(2), causal=False, softmax_scale=None)
        invoke_quant(quant, ctx.reshape_as(hidden), scale)
        self.proj(quant, scale, buf.in_out_fc2_act_buffer)
        hidden = hidden + buf.in_out_fc2_act_buffer
        self.norm2(hidden, quant, scale)
        self.fc1(quant, scale, buf.fc1_buffer)
        gelu_and_quant(buf.quantized_mlp_act_buffer, buf.fc1_buffer, scale, buf.tmp)
        self.fc2(buf.quantized_mlp_act_buffer, scale, buf.in_out_fc2_act_buffer)
        return hidden + buf.in_out_fc2_act_buffer


class QuantSiglipEncoder(nn.Module):
    def __init__(self, module, bsz=64, seqlen=1024):
        super().__init__()
        self.config, self.bsz, self.seqlen = module.config, bsz, seqlen
        self.layers = [SiglipInt8Block(layer) for layer in module.layers]
        self.buffer = ActivationBuffer(module)
        self.buffer.allocate_activation_buffer(bsz*seqlen)

    def forward(self, inputs_embeds, attention_mask=None, output_attentions=None, output_hidden_states=None, return_dict=None):
        batch, length, width = inputs_embeds.shape
        if (batch, length) != (self.bsz, self.seqlen):
            self.buffer.allocate_activation_buffer(batch*length)
            self.bsz, self.seqlen = batch, length
        keep = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        x, states = inputs_embeds, []
        for layer in self.layers:
            if keep:
                states.append(x.reshape(batch, length, width))
            x = layer(x, self.buffer, batch, length)
        y = x.reshape(batch, length, width)
        all_states = tuple(states + [y]) if keep else None
        if self.config.use_return_dict if return_dict is None else return_dict:
            return BaseModelOutput(last_hidden_state=y, hidden_states=all_states)
        return (x, all_states) if keep else (x,)
