import runpy
import sys

import pytest
import torch


def split_checkpoint(*arguments):
    script = "tinychat/split_ckpt.py"
    previous_argv = sys.argv
    try:
        sys.argv = [script, *map(str, arguments)]
        runpy.run_path(script, run_name="__main__")
    finally:
        sys.argv = previous_argv


def read_shard(directory, key):
    shard = torch.load(directory / (key + ".pt"), weights_only=True)
    assert set(shard) == {key}
    return shard[key]


def assert_reported_count(capsys, count):
    assert capsys.readouterr().out == (
        f"Finished splitting the original checkpoint into {count} shards.\n"
    )


def test_split_into_named_shards_then_update_one(tmp_path, capsys):
    source = tmp_path / "model.pt"
    directory = tmp_path / "output" / "shards"
    weights_key = "model.layers.0.proj.qweight"
    bias_key = "model.layers.0.proj.bias"
    filenames = {weights_key + ".pt", bias_key + ".pt"}
    weights = torch.tensor(
        [[-32768, 32767], [42, -17]], dtype=torch.int16, device="cpu"
    )
    bias = torch.tensor([-1.5, 0.125], dtype=torch.float32, device="cpu")
    torch.save({weights_key: weights, bias_key: bias}, source)

    split_checkpoint("--input_path", source, "--output_path", directory)

    assert_reported_count(capsys, 2)
    assert {path.name for path in directory.iterdir()} == filenames
    torch.testing.assert_close(
        read_shard(directory, weights_key), weights, rtol=0, atol=0
    )
    torch.testing.assert_close(read_shard(directory, bias_key), bias)

    replacement = weights.new_tensor([[3, 1, 4]])
    torch.save({weights_key: replacement}, source)
    split_checkpoint("--input_path", source, "--output_path", directory)

    assert_reported_count(capsys, 1)
    assert {path.name for path in directory.iterdir()} == filenames
    torch.testing.assert_close(
        read_shard(directory, weights_key), replacement, rtol=0, atol=0
    )
    torch.testing.assert_close(read_shard(directory, bias_key), bias)


def test_default_directory_strips_only_the_final_pt_suffix(tmp_path, capsys):
    source = tmp_path / "model.pt.backup.pt"
    directory = tmp_path / "model.pt.backup"
    torch.save({}, source)
    split_checkpoint("--input_path", source)

    assert_reported_count(capsys, 0)
    assert list(directory.iterdir()) == []

    step = torch.tensor(19, dtype=torch.int64, device="cpu")
    torch.save({"step": step}, source)
    split_checkpoint("--input_path", source)

    assert_reported_count(capsys, 1)
    assert [path.name for path in directory.iterdir()] == ["step.pt"]
    torch.testing.assert_close(read_shard(directory, "step"), step, rtol=0, atol=0)


def test_split_requires_an_input_path(tmp_path):
    with pytest.raises(AssertionError) as failure:
        split_checkpoint("--output_path", tmp_path / "shards")
    assert str(failure.value) == "Please specify the path to the original checkpoint."
