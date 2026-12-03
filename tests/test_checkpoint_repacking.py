import subprocess
import sys
from pathlib import Path

import torch


def test_repack_int4_checkpoint(tmp_path):
    source = tmp_path / "v1.pt"
    destination = tmp_path / "v2.pt"
    # Each row has a distinct nibble repeated across all 64 input channels.
    # The last two rows set the sign bit of every packed input word.
    words = torch.tensor([0x11111111, 0x33333333, -0x77777778, -1], dtype=torch.int32)
    scales = torch.tensor([[1, 2], [2, 3], [3, 4], [4, 5]], dtype=torch.float16)
    bias = torch.arange(4)
    torch.save(
        {
            "proj.qweight": words[:, None].repeat(1, 8),
            "proj.scales": scales,
            "proj.qzeros": torch.full((4, 1), 0x72, dtype=torch.int32),
            "proj.bias": bias,
        },
        source,
    )

    script = Path("tinychat/offline-weight-repacker.py")
    subprocess.run(
        [sys.executable, str(script), "--input", str(source), "--output", str(destination)],
        check=True,
    )
    result = torch.load(destination, weights_only=True)
    assert set(result) == {"proj.qweight", "proj.scales", "proj.scaled_zeros", "proj.bias"}
    expected_weights = torch.tensor([0x1111, 0x3333, -0x7778, -1], dtype=torch.int16)
    torch.testing.assert_close(result["proj.qweight"], expected_weights.repeat_interleave(16)[None])
    torch.testing.assert_close(result["proj.scales"], scales.T)
    torch.testing.assert_close(result["proj.scaled_zeros"], -(scales * torch.tensor([2, 7])).T)
    torch.testing.assert_close(result["proj.bias"], bias)
