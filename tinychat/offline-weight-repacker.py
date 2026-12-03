import argparse
from collections import OrderedDict

import torch

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from awq.utils.int4 import pack_intweight, unpack_int32


def qweight_unpack(qweight):
    assert qweight.dtype is torch.int32
    return unpack_int32(qweight)


packing_v2_from_unpacked = pack_intweight


def qweight_pack_v1_to_v2(qweight, interleave, kstride):
    return pack_intweight(qweight_unpack(qweight), interleave, kstride)


def multiply_scale_qzero_negative(scales, qzeros, zp_shift=-8):
    groups = torch.arange(scales.size(1), device=qzeros.device)
    words = qzeros[:, groups // 8]
    points = ((words >> (4 * (groups % 8)).to(words.dtype)) & 15).to(scales.dtype)
    return -(points * scales + scales * zp_shift)


def offline_repacker():
    cli = argparse.ArgumentParser()
    base = "./vicuna-7b-w4-g128-awq"
    cli.add_argument("--input", default=base + ".pt")
    cli.add_argument("--output", default=base + "-v2.pt")
    options = cli.parse_args()
    weights = torch.load(options.input)
    converted = OrderedDict()
    for name, tensor in weights.items():
        assert type(tensor) is torch.Tensor
        if "qweight" in name:
            print("repacking:", name)
            converted[name] = qweight_pack_v1_to_v2(tensor, 4, 64)
        elif "scales" in name:
            zero_name = name.replace("scales", "qzeros")
            for key in (name, zero_name):
                print("repacking:", key)
            converted[name] = tensor.transpose(0, 1).contiguous()
            offsets = multiply_scale_qzero_negative(tensor, weights[zero_name], 0)
            converted[name.replace("scales", "scaled_zeros")] = offsets.transpose(0, 1).contiguous()
        elif "qzeros" not in name:
            print("copying:", name)
            converted[name] = tensor
    torch.save(converted, options.output)


if __name__ == "__main__":
    offline_repacker()
