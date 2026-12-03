import torch


class ActivationBuffer:
    def __init__(self, model):
        self.model_class = type(model).__name__
        assert self.model_class == "SiglipEncoder", f"model_class: {self.model_class} is currently not supported."
        self.model_dtype = model.layers[0].self_attn.k_proj.weight.dtype
        assert self.model_dtype == torch.float16, f"model_dtype is expected to be fp16. Current: {self.model_dtype}."
        self.device = "cuda"
        self.hidden_size, self.intermediate_size = model.config.hidden_size, model.config.intermediate_size

    def allocate_activation_buffer(self, batched_seq_len):
        if self.model_class != "SiglipEncoder":
            raise NotImplementedError(f"model_class: {self.model_class} is currently not supported.")
        n, h, m = batched_seq_len, self.hidden_size, self.intermediate_size
        def storage(width, dtype):
            return torch.empty(n*width, device=self.device, dtype=dtype)
        def view(base, width, offset=0):
            return base.narrow(0, n*offset, n*width).view(n, width)
        self.act_buffer = storage(max(3*h, 2*m), self.model_dtype)
        self.qkv_proj_act_buffer = view(self.act_buffer, 3*h)
        self.in_out_fc2_act_buffer = view(self.act_buffer, h)
        self.fc1_buffer, self.actfn_buffer = view(self.act_buffer, m), view(self.act_buffer, m, m)
        self.quantized_act_buffer = storage(max(h, m), torch.int8)
        self.quantized_hidden_states_buffer = view(self.quantized_act_buffer, h)
        self.quantized_mlp_act_buffer = view(self.quantized_act_buffer, m)
        self.quantized_scale_buffer, self.tmp = storage(1, self.model_dtype), storage(m, self.model_dtype)
