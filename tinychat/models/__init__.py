from importlib import import_module

_models = {
    "FalconForCausalLM": "falcon", "LlamaForCausalLM": "llama", "MPTForCausalLM": "mpt",
    "LlavaLlamaForCausalLM": "llava_llama", "Qwen2ForCausalLM": "qwen2", "InternVL3": "internvl3",
}


def __getattr__(name):
    if name not in _models:
        raise AttributeError(name)
    cls = getattr(import_module("." + _models[name], __name__), name)
    globals()[name] = cls
    return cls


__all__ = [name for name in _models if name != "InternVL3"]
try:
    from .falcon import FalconForCausalLM
    from .llama import LlamaForCausalLM
    from .mpt import MPTForCausalLM
    from .llava_llama import LlavaLlamaForCausalLM
    from .qwen2 import Qwen2ForCausalLM
except ModuleNotFoundError as error:
    if error.name not in {"torch", "transformers"}:
        raise
else:
    try:
        from .internvl3 import InternVL3
    except ImportError:
        print("InternVL3 model import failure. To activate, please install VILA at https://github.com/NVlabs/VILA.")
    else:
        __all__.append("InternVL3")
