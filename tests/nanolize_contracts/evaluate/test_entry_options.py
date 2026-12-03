import ast
import re
import runpy
import sys

import pytest


@pytest.fixture(autouse=True)
def local_datasets(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets-cache"))
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setenv("LANGUAGE", "C")


def run_cli(*arguments):
    previous = sys.argv
    sys.argv = ["awq/entry.py", *map(str, arguments)]
    try:
        runpy.run_module("awq.entry", run_name="__main__")
    finally:
        sys.argv = previous


def read_settings_and_messages(capsys):
    config_line, *messages = capsys.readouterr().out.splitlines()
    label, settings = config_line.split(":", 1)
    assert label == "Quantization config"
    return ast.literal_eval(settings.strip()), messages


def test_help_lists_quantization_evaluation_and_vila_options(capsys):
    with pytest.raises(SystemExit) as stop:
        run_cli("--help")
    assert stop.value.code == 0
    help_text = capsys.readouterr().out
    assert set(re.findall(r"--[a-z][a-z0-9_-]*", help_text)) == {
        "--help", "--model_path", "--dtype", "--batch_size", "--tasks",
        "--output_path", "--num_fewshot", "--parallel", "--max_memory",
        "--auto_parallel", "--w_bit", "--q_group_size", "--no_zero_point",
        "--q_backend", "--dump_quant", "--dump_fake", "--load_quant",
        "--run_awq", "--dump_awq", "--load_awq", "--vila-15", "--vila-20",
        "--smooth_scale", "--media_path", "--act_scale_path",
    }
    unwrapped = " ".join(help_text.split())
    assert "--dtype {float16,bfloat16}" in unwrapped
    assert "--q_backend {fake,real}" in unwrapped
    assert "--max_memory [MAX_MEMORY ...]" in unwrapped
    assert "--media_path MEDIA_PATH [MEDIA_PATH ...]" in unwrapped


@pytest.mark.parametrize(
    "option, value, reason",
    [
        ("--q_backend", "mixed", "invalid choice: 'mixed' (choose from 'fake', 'real')"),
        ("--dtype", "float32", "invalid choice: 'float32' (choose from 'float16', 'bfloat16')"),
        ("--w_bit", "four", "invalid int value: 'four'"),
        ("--q_group_size", "2.5", "invalid int value: '2.5'"),
    ],
)
def test_invalid_option_value_is_reported_before_model_loading(option, value, reason, capsys):
    with pytest.raises(SystemExit) as stop:
        run_cli(option, value)
    assert stop.value.code == 2
    captured = capsys.readouterr()
    assert "Quantization config:" not in captured.out
    assert captured.err.splitlines()[-1] == f"entry.py: error: argument {option}: {reason}"


def test_media_option_requires_at_least_one_path(capsys):
    with pytest.raises(SystemExit) as stop:
        run_cli("--model_path", "NVILA", "--vila-20", "--media_path")
    assert stop.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "entry.py: error: argument --media_path: expected at least one argument"
    )


def test_cached_awq_skips_search_even_when_the_model_is_missing(tmp_path, capsys):
    model = tmp_path / "absent-model"
    results = tmp_path / "existing.json"
    results.write_bytes(b"{}")
    cache = tmp_path / "calibration.pt"
    arguments = (
        "--model_path", model, "--run_awq", "--dump_awq", cache,
        "--output_path", results, "--max_memory",
    )
    with pytest.raises(FileNotFoundError) as missing:
        run_cli(*arguments)
    assert str(missing.value) == f"{model} not found!"
    status = f"Results {results} already generated. Overwrite."
    settings, messages = read_settings_and_messages(capsys)
    assert settings == {"zero_point": True, "q_group_size": -1}
    assert messages == [status]
    assert not cache.exists()

    cache.write_bytes(b"previous calibration")
    with pytest.raises(SystemExit) as stop:
        run_cli(*arguments, "--w_bit", 4, "--q_group_size", 128, "--no_zero_point")
    assert stop.value.code is None
    settings, messages = read_settings_and_messages(capsys)
    assert settings == {"zero_point": False, "q_group_size": 128}
    assert messages == [status, f"Found existing AWQ results {cache}, exit."]
    assert cache.read_bytes() == b"previous calibration"
    assert results.read_bytes() == b"{}"


def test_cached_vila_smoothing_exits_unless_an_export_is_requested(tmp_path, capsys):
    model = tmp_path / "NVILA"
    scales = tmp_path / "vision.pt"
    scales.write_bytes(b"cached smooth scales")
    arguments = (
        "--model_path", model, "--vila-20", "--smooth_scale",
        "--act_scale_path", scales, "--media_path", "first.mp4", "second.mp4",
    )
    expected_settings = {"zero_point": True, "q_group_size": -1}
    expected_messages = [f"Found existing Smooth Scales {scales}, skip."]
    with pytest.raises(SystemExit) as stop:
        run_cli(*arguments)
    assert stop.value.code is None
    settings, messages = read_settings_and_messages(capsys)
    assert settings == expected_settings
    assert messages == expected_messages

    with pytest.raises(FileNotFoundError) as missing:
        run_cli(*arguments, "--dump_quant", tmp_path / "packed.pt")
    assert str(missing.value) == f"{model} not found!"
    settings, messages = read_settings_and_messages(capsys)
    assert settings == expected_settings
    assert messages == expected_messages
    assert scales.read_bytes() == b"cached smooth scales"
