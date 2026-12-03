from torch import nn, empty_like


class FTLlamaRMSNorm(nn.Module):
    def __init__(self, weight, eps=1e-6):
        super().__init__()
        self.weight, self.variance_epsilon = weight, eps

    def forward(self, x):
        from awq_inference_engine import layernorm_forward_cuda
        dst = empty_like(x)
        layernorm_forward_cuda(x, self.weight, dst, self.variance_epsilon)
        return dst


def make_quant_norm(model):
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    for path, layer in model.named_modules():
        if isinstance(layer, LlamaRMSNorm):
            parent, _, child = path.rpartition(".")
            setattr(model.get_submodule(parent), child, FTLlamaRMSNorm(layer.weight, layer.variance_epsilon))
