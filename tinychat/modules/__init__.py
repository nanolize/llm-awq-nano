from .fused_attn import make_quant_attn
from .fused_mlp import make_fused_mlp
from .fused_norm import make_quant_norm
from .fused_vision_attn import make_fused_vision_attn

try:
    from .fused_siglipdecoder import QuantSiglipEncoder
    from .fused_internencoder import QuantInternVisionEncoder
except ImportError:
    print("InternVL3 model import failure. To activate, please install VILA at https://github.com/NVlabs/VILA.")
