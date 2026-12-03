import runpy
import sys

import pytest
import torch


def repack(source, destination):
    script = "tinychat/offline-weight-repacker.py"
    previous_argv = sys.argv
    try:
        sys.argv = [script, "--input", str(source), "--output", str(destination)]
        runpy.run_path(script, run_name="__main__")
    finally:
        sys.argv = previous_argv


def test_packed_words_across_row_groups_and_strides(tmp_path, capsys):
    source = tmp_path / "weights.pt"
    destination = tmp_path / "packed.pt"
    weights = torch.zeros((8, 16), dtype=torch.int32, device="cpu")
    weights[0, :4] = weights.new_tensor(
        [0x76543210, 0x01234567, -0x01234568, -0x76543211]
    )
    weights[1, 4:8] = -1
    weights[2, 3] = 2**31 - 1
    weights[3, 8] = -(2**31)
    weights[4, 7] = 0x11111111
    weights[7, 15] = -1
    torch.save({"proj.qweight": weights}, source)

    repack(source, destination)

    assert capsys.readouterr().out == "repacking: proj.qweight\n"
    result = torch.load(destination, weights_only=True)
    assert set(result) == {"proj.qweight"}
    expected = torch.zeros((2, 128), dtype=torch.int16, device="cpu")
    # Four different V1 words supply one nibble each to every V2 word here.
    expected[0, :8] = torch.tensor(
        [0xF870, 0xE961, 0xDA52, 0xCB43, 0xBC34, 0xAD25, 0x9E16, 0x8F07],
        dtype=torch.int32,
        device="cpu",
    ).to(torch.int16)
    expected[0, 24:32] = -1
    expected[0, 32:39] = -0x1000
    expected[0, 39] = 0x7000
    expected[0, 119] = 8
    expected[1, 8:16] = 0x1000
    expected[1, 120:] = -0x1000
    torch.testing.assert_close(result["proj.qweight"], expected, rtol=0, atol=0)


def test_scales_use_the_matching_packed_zero_points(tmp_path, capsys):
    source = tmp_path / "groups.pt"
    destination = tmp_path / "converted.pt"
    scales = torch.tensor(
        [
            [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5],
            [2, 2, 1, 0.5, 1.5, 2.5, 3, 1, 0.25],
        ],
        dtype=torch.float16,
        device="cpu",
    )
    zeros = torch.tensor(
        [[0x76543210, -1], [-0x01234568, 0x72]], dtype=torch.int32, device="cpu"
    )
    bias = torch.tensor([-0.125, 3.75], dtype=torch.float32, device="cpu")
    other_scales = scales.new_tensor([[2.0, 0.25]])
    torch.save(
        {
            "k.qzeros": zeros,
            "v.scales": other_scales,
            "k.bias": bias,
            "k.scales": scales,
            "v.qzeros": zeros.new_tensor([[0xA3]]),
        },
        source,
    )

    repack(source, destination)

    assert capsys.readouterr().out == (
        "repacking: v.scales\n"
        "repacking: v.qzeros\n"
        "copying: k.bias\n"
        "repacking: k.scales\n"
        "repacking: k.qzeros\n"
    )
    result = torch.load(destination, weights_only=True)
    assert set(result) == {
        "k.scales",
        "k.scaled_zeros",
        "v.scales",
        "v.scaled_zeros",
        "k.bias",
    }
    expected_zeros = scales.new_tensor(
        [
            [0, -16],
            [-1, -18],
            [-3, -10],
            [-6, -5.5],
            [-10, -18],
            [-15, -32.5],
            [-21, -42],
            [-28, -15],
            [-67.5, -0.5],
        ]
    )
    torch.testing.assert_close(result["k.scaled_zeros"], expected_zeros)
    torch.testing.assert_close(result["k.scales"], scales.T)
    torch.testing.assert_close(
        result["v.scaled_zeros"], scales.new_tensor([[-6], [-2.5]])
    )
    torch.testing.assert_close(result["v.scales"], other_scales.T)
    torch.testing.assert_close(result["k.bias"], bias)


def test_missing_zero_points_then_retry_with_empty_checkpoint(tmp_path):
    source = tmp_path / "input.pt"
    destination = tmp_path / "output.pt"
    bias = torch.tensor([5, -9], dtype=torch.int32, device="cpu")
    torch.save({"bias": bias}, source)
    repack(source, destination)

    torch.save({"proj.scales": torch.ones((2, 1), device="cpu")}, source)
    with pytest.raises(KeyError) as failure:
        repack(source, destination)
    assert failure.value.args == ("proj.qzeros",)
    previous = torch.load(destination, weights_only=True)
    assert set(previous) == {"bias"}
    torch.testing.assert_close(previous["bias"], bias, rtol=0, atol=0)

    torch.save({}, source)
    repack(source, destination)
    assert torch.load(destination, weights_only=True) == {}


@pytest.mark.parametrize("shape", [(3, 8), (5, 8), (4, 4), (4, 9)])
def test_rejects_incomplete_v2_weight_tiles(tmp_path, shape):
    source = tmp_path / "partial.pt"
    destination = tmp_path / "converted.pt"
    weights = torch.zeros(shape, dtype=torch.int32, device="cpu")
    torch.save({"proj.qweight": weights}, source)

    with pytest.raises(ValueError):
        repack(source, destination)
    assert not destination.exists()
