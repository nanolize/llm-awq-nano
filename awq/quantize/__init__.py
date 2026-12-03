from .w8a8_linear import (
    FakeW8A8Linear,
    W8A8OF16LinearDynamicInputScale,
    W8A8OF16LinearStaticScale,
    fake_quant,
)
from .smooth import get_act_scales, get_smooth_scale, get_static_decoder_layer_scales, smooth_lm, smooth_ln_fcs
