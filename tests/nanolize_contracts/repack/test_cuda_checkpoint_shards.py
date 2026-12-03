import runpy
import sys

import pytest
import torch


def run_program(script, *options):
    previous_argv = sys.argv
    try:
        sys.argv = [script, *map(str, options)]
        runpy.run_path(script, run_name="__main__")
    finally:
        sys.argv = previous_argv


def test_repack_and_split_a_checkpoint_with_cuda_and_cpu_tensors(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to load a checkpoint containing CUDA tensors")
    source = tmp_path / "v1.pt"
    converted = tmp_path / "v2.pt"
    shards = tmp_path / "shards"
    weights = torch.zeros((4, 8), dtype=torch.int32, device="cuda")
    weights[1, 4:8] = -1
    scales = torch.tensor(
        [[0.5], [2], [0.125], [1.5]], dtype=torch.float16, device="cuda"
    )
    zeros = torch.tensor([[15], [0], [0x13], [8]], dtype=torch.int32, device="cuda")
    bias = torch.tensor([0.25, -1, 0, 5.5], dtype=torch.float32, device="cpu")
    torch.save(
        {
            "proj.qweight": weights,
            "proj.scales": scales,
            "proj.qzeros": zeros,
            "proj.bias": bias,
        },
        source,
    )

    run_program(
        "tinychat/offline-weight-repacker.py", "--input", source, "--output", converted
    )
    run_program(
        "tinychat/split_ckpt.py", "--input_path", converted, "--output_path", shards
    )

    packed = torch.zeros((1, 64), dtype=torch.int16, device="cuda")
    packed[0, 24:32] = -1
    expected = {
        "proj.qweight": packed,
        "proj.scales": scales.T,
        "proj.scaled_zeros": scales.new_tensor([[-7.5, 0, -0.375, -12]]),
        "proj.bias": bias,
    }
    assert {path.name for path in shards.iterdir()} == {key + ".pt" for key in expected}
    for key, value in expected.items():
        shard = torch.load(shards / (key + ".pt"), weights_only=True)
        assert set(shard) == {key}
        if value.is_floating_point():
            torch.testing.assert_close(shard[key], value, rtol=1e-3, atol=1e-4)
        else:
            torch.testing.assert_close(shard[key], value, rtol=0, atol=0)
