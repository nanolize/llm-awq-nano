import time
import torch
from torch import nn
from transformers.models.qwen2 import Qwen2ForCausalLM as HFQwen
from transformers.activations import ACT2FN
from .llama import RMSNorm, LlamaMLP, Transformer, TransformerBlock
from .attention import RotaryAttention


def disable_init():
    from transformers import modeling_utils
    for name in ("kaiming_uniform_", "kaiming_normal_", "uniform_", "normal_"):
        setattr(nn.init, name, lambda *args, **kwargs: None)
    modeling_utils._init_weights = False


class Qwen2AttentionFused(RotaryAttention):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.layer_idx = layer_idx
        if layer_idx is None:
            print(f"Instantiating {type(self).__name__} without passing `layer_idx` is not recommended and will to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` when creating this class.")
        if config.hidden_size % config.num_attention_heads:
            raise ValueError(f"hidden_size must be divisible by num_heads (got `hidden_size`: {config.hidden_size} and `num_heads`: {config.num_attention_heads}).")
        self.is_causal, self.attention_dropout = True, config.attention_dropout
        self.project(config, True)

    def forward(self, x, start_pos, freqs, mask, chunk_prefilling=False):
        return self.projected_attention(x, start_pos, freqs, mask, chunk_prefilling)


class Qwen2MLP(LlamaMLP):
    def __init__(self, config):
        super().__init__(config)
        self.act_fn = ACT2FN[config.hidden_act]


class Qwen2DecoderLayer(TransformerBlock):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen2AttentionFused(config, layer_idx)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm, self.post_attention_layernorm = (RMSNorm(self.hidden_size, config.rms_norm_eps) for _ in range(2))


class Qwen2Model(Transformer):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.padding_idx = config.pad_token_id
        self.build(config, self.padding_idx, lambda i: Qwen2DecoderLayer(config, i))

    def forward(self, input_ids=None, start_pos=0, inputs_embeds=None, chunk_prefilling=False):
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        return self.run_layers(x, start_pos, chunk_prefilling, False)

    def forwardfp16(self, input_ids=None, start_pos=0, inputs_embeds=None, chunk_prefilling=False):
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        return self.run_layers(x, start_pos, chunk_prefilling, True)


class Qwen2ForCausalLM(HFQwen):
    def __init__(self, config):
        disable_init()
        super().__init__(config)
        self.model, self.vocab_size = Qwen2Model(config), config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)

    @torch.inference_mode()
    def forward(self, input_ids, start_pos=0, inputs_embeds=None, chunk_prefilling=False, quant=True):
        run = self.model if quant else self.model.forwardfp16
        return self.lm_head(run(input_ids, start_pos, inputs_embeds, chunk_prefilling))

    def benchmark(self, inputs_embeds, attention_mask, max_output=128, quant_llm=True):
        count = inputs_embeds.size(1)
        for _ in range(10):
            torch.cuda.synchronize()
            start = time.time()
            logits = self(None, 0, inputs_embeds, quant=quant_llm)
            torch.cuda.synchronize()
            elapsed = time.time() - start
        print(f"LLM TTFT: {elapsed:.6f} s for {count} tokens")
        out = [logits.argmax(keepdim=True)[0]]
        torch.cuda.synchronize()
        start = time.time()
        for step in range(max_output):
            out.append(self(out[-1], count+step).argmax(keepdim=True)[0])
        torch.cuda.synchronize()
        print(f"Decoding througput: {max_output/(time.time()-start):.6f} tokens/s")
        return torch.cat(out, 1)
