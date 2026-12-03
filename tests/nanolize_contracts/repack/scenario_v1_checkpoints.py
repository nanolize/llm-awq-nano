import os
import runpy
import sys
from pathlib import Path

import torch


def run_repacker(script, *options):
    previous_argv = sys.argv
    try:
        sys.argv = [str(script), *map(str, options)]
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = previous_argv


def convert(tmp_path, checkpoint):
    source = tmp_path / "v1.pt"
    destination = tmp_path / "v2.pt"
    torch.save(checkpoint, source)
    run_repacker(
        "tinychat/offline-weight-repacker.py",
        "--input", source, "--output", destination,
    )
    return torch.load(destination, weights_only=True)


def scenario_default_checkpoint_names(tmp_path):
    script = Path("tinychat/offline-weight-repacker.py").resolve()
    weight = torch.tensor([1.25, -0.5], dtype=torch.float32, device="cpu")
    torch.save({"norm.weight": weight}, tmp_path / "vicuna-7b-w4-g128-awq.pt")
    previous_directory = Path.cwd()
    try:
        os.chdir(tmp_path)
        run_repacker(script)
    finally:
        os.chdir(previous_directory)
    output = torch.load(tmp_path / "vicuna-7b-w4-g128-awq-v2.pt", weights_only=True)
    return {key: tensor.tolist() for key, tensor in output.items()}


def scenario_layers_with_zero_input_or_output_channels(tmp_path):
    result = convert(
        tmp_path,
        {
            "no_outputs.qweight": torch.empty((0, 8), dtype=torch.int32, device="cpu"),
            "no_inputs.qweight": torch.empty((4, 0), dtype=torch.int32, device="cpu"),
            "no_inputs.scales": torch.empty((4, 0), dtype=torch.float16, device="cpu"),
            "no_inputs.qzeros": torch.empty((4, 0), dtype=torch.int32, device="cpu"),
        },
    )
    return {key: [list(value.shape), str(value.dtype)] for key, value in result.items()}


def scenario_packed_zeros_without_scales(tmp_path):
    result = convert(
        tmp_path,
        {
            "proj.qzeros": torch.tensor([[0x6F]], dtype=torch.int32, device="cpu"),
            "proj.bias": torch.tensor([2.25], dtype=torch.float16, device="cpu"),
        },
    )
    return {key: value.tolist() for key, value in result.items()}


def scenario_int16_in_place_of_v1_packed_words(tmp_path):
    result = convert(
        tmp_path, {"proj.qweight": torch.zeros((4, 8), dtype=torch.int16, device="cpu")}
    )
    return {key: value.tolist() for key, value in result.items()}


def scenario_non_tensor_in_repacker_input(tmp_path):
    result = convert(tmp_path, {"step": 7})
    return sorted(result)
