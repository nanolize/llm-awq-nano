import gc
from pathlib import Path
import torch
from torch import nn
from tqdm import tqdm
from . import constants

version_message = ("\n[Warning] The awq quantized checkpoint seems to be in v1 format. \n"
    "If the model cannot be loaded successfully, please use the latest awq library to re-quantized the model, "
    "or repack the current checkpoint with tinychat/offline-weight-repacker.py\n")


def ckpt_version_check(quant_path):
    if not str(quant_path).endswith("v2.pt"):
        print(version_message)


def mem_efficient_load_checkpoint(model, ckpts_folder):
    paths = list(Path(ckpts_folder).glob("*.pt"))
    keys = sorted(model.state_dict())
    assert len(keys) == len(paths), (f"The number of checkpoint files do not match the model. \n Model has {len(keys)} keys, "
                                    f"while finding {len(paths)} checkpoint files in the folder.")
    for expected, actual in zip(keys, sorted(p.stem for p in paths)):
        assert expected == actual, f"The checkpoint files do not match the model. \nmodel key {expected} != checkpoint key {actual}"
    for path in tqdm(paths, desc="Loading checkpoint shards"):
        model.load_state_dict(torch.load(path, map_location=torch.device("cpu")), strict=False)
        gc.collect()
    return model


def _load(model, checkpoint, device, dispatch):
    if constants.mem_efficient_load:
        assert Path(checkpoint).is_dir(), ("You are in mem_efficient_load mode. \n Please set --load_quant the path "
                                           "to the folder containing all checkpoint files.")
        return mem_efficient_load_checkpoint(model, checkpoint).to(device)
    ckpt_version_check(checkpoint)
    for _ in tqdm(range(1), desc="Loading checkpoint"):
        if dispatch:
            from accelerate import load_checkpoint_and_dispatch
            model = load_checkpoint_and_dispatch(model, checkpoint, no_split_module_classes=[
                "OPTDecoderLayer", "LlamaDecoderLayer", "BloomBlock", "MPTBlock", "DecoderLayer", "CLIPEncoderLayer"])
        else:
            if str(checkpoint).endswith(".safetensors"):
                from safetensors.torch import load_file
                state = load_file(checkpoint)
            else:
                state = torch.load(checkpoint)
            model.load_state_dict(state)
    return model.to(device)


def load_awq_model(model, checkpoint, w_bit, group_size, device):
    from awq.quantize.quantizer import real_quantize_model_weight
    real_quantize_model_weight(model, w_bit, dict(zero_point=True, q_group_size=group_size), init_only=True)
    for option in ("tie_encoder_decoder", "tie_word_embeddings"):
        if hasattr(model.config, option):
            setattr(model.config, option, False)
    return _load(model, checkpoint, device, True)


def find_layers(module, layers=[nn.Linear], name=""):
    return {key: layer for key, layer in module.named_modules(prefix=name) if type(layer) in layers}


def make_quant_linear(module, names, w_bit, groupsize, device, name=""):
    from awq.quantize.qmodule import WQLinear
    for path in names:
        if name and not path.startswith(name + "."):
            continue
        local = path[len(name)+1:] if name else path
        parent, _, attr = local.rpartition(".")
        owner = module.get_submodule(parent)
        src = getattr(owner, attr)
        if not isinstance(src, WQLinear):
            setattr(owner, attr, WQLinear(w_bit, groupsize, src.in_features, src.out_features,
                                          src.bias is not None, device, dtype=src.weight.dtype))


def load_awq_llama_fast(model, checkpoint, w_bit, group_size, device):
    layers = find_layers(model)
    layers.pop("lm_head", None)
    make_quant_linear(model, layers, w_bit, group_size, device)
    del layers
    return _load(model, checkpoint, device, False)
