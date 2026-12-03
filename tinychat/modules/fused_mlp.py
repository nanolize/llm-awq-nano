from torch import nn
from torch.nn import functional as F


class QuantLlamaMLP(nn.Module):
    def __init__(self, gate_proj, down_proj, up_proj):
        super().__init__()
        self.down_proj, self.w_bit = down_proj, gate_proj.w_bit
        self.in_features, self.intermediate_size = gate_proj.in_features, gate_proj.out_features
        self.out_features, self.split_k_iters = down_proj.out_features, down_proj.split_k_iters
        for prefix, layer in [("gate", gate_proj), ("up", up_proj)]:
            for key in ("qweight", "scales", "scaled_zeros"):
                self.register_buffer(f"{prefix}_proj_{key}", getattr(layer, key))

    def our_llama_mlp(self, x):
        import awq_inference_engine as ops
        rows = x.numel() // x.size(-1)
        def apply(w, s, z):
            if rows >= 8:
                return ops.gemm_forward_cuda_new(x, w, s, z - s*8)
            return ops.gemv_forward_cuda_new(x, w, s, z, rows, self.intermediate_size, self.in_features,
                                             self.down_proj.group_size)
        gate = apply(self.gate_proj_qweight, self.gate_proj_scales, self.gate_proj_scaled_zeros)
        return F.silu(gate) * apply(self.up_proj_qweight, self.up_proj_scales, self.up_proj_scaled_zeros)

    def forward(self, x):
        act = self.our_llama_mlp(x)
        return self.down_proj(act)


def make_fused_mlp(m, parent_name=""):
    make_fused_mlp.called = True
    if type(m).__name__ == "LlamaMLP":
        return QuantLlamaMLP(gate_proj=m.gate_proj, down_proj=m.down_proj, up_proj=m.up_proj)
    for name, child in m.named_children():
        converted = make_fused_mlp(child)
        if converted is not child:
            setattr(m, name, converted)
    return m
