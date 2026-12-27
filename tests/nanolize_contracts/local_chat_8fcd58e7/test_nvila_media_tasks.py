import io
import json
import os
import re
import runpy
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image
from transformers.modeling_utils import no_init_weights


_DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "assets" / "NVILA-Lite-2B"
MODEL = str(Path(os.environ.get("NVILA_MODEL_PATH", _DEFAULT_MODEL)).expanduser().resolve())


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "red.png"
    Image.new("RGB", (2, 2), color="red").save(path)
    return str(path)


@pytest.fixture
def launch():
    if not torch.cuda.is_available():
        pytest.skip("NVILA inference requires CUDA")
    torch.cuda.init()
    old_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    old_linear_reset = torch.nn.Linear.reset_parameters
    old_norm_reset = torch.nn.LayerNorm.reset_parameters
    init = torch.nn.init
    initializers = init.kaiming_uniform_, init.kaiming_normal_, init.uniform_, init.normal_

    def invoke(script, *options, conversation=""):
        path = f"tinychat/{script}.py"
        argv, stdin = sys.argv, sys.stdin
        try:
            sys.argv = [path, *options]
            sys.stdin = io.StringIO(conversation)
            with no_init_weights(False):
                runpy.run_path(path, run_name="__main__")
        finally:
            sys.argv, sys.stdin = argv, stdin
            init.kaiming_uniform_, init.kaiming_normal_, init.uniform_, init.normal_ = initializers
            torch.nn.Linear.reset_parameters = old_linear_reset
            torch.nn.LayerNorm.reset_parameters = old_norm_reset
            if old_devices is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_devices

    return invoke


def test_nvila_image_session_exits_on_empty_input(launch, image_path, capsys):
    launch(
        "nvila_demo", "--device", "cuda:0", "--model-path", MODEL,
        "--model_type", "nvila", "--max_seq_len", "512", "--media", image_path,
        "--empty-prompt", conversation="\n",
    )
    assert capsys.readouterr().out.endswith("=" * 50 + "\nInput: " + "-" * 50 + "\nEXIT...\n")


def test_nvila_all_tasks_on_a_single_frame(launch, image_path, tmp_path, capsys):
    # Use the supplied weights with a one-frame sampling configuration. A
    # directory of frames is a local video input and needs no video codec.
    root = Path(MODEL)
    config = json.loads((root / "config.json").read_bytes())
    config["num_video_frames"] = 1
    for component in ("llm", "vision_tower", "mm_projector"):
        config[f"{component}_cfg"] = str(root / component)
    model_dir = tmp_path / "one-frame"
    model_dir.mkdir()
    (model_dir / "config.json").write_bytes(json.dumps(config).encode("utf-8"))
    frames = tmp_path / "frames"
    frames.mkdir()
    Image.new("RGB", (2, 2), color="blue").save(frames / "001.png")
    launch(
        "nvila_benchmark", "-m", str(model_dir), "-c", "auto", "--device", "cuda:0",
        "--max_seq_len", "512", "--image_path", image_path, "--video_path", str(frames),
        "--all_task",
    )
    output = capsys.readouterr().out
    lines = output.splitlines()
    report = lines[lines.index("Video_Caption") - 1:]
    # A single square tile has the same shape in all tasks. Their prompts
    # differ, so each time-to-first-token report has its own context length.
    expected = []
    for task, tokens in (
        ("Video_Caption", 156), ("Video_QA", 172),
        ("Image_Caption", 147), ("Image_QA", 170),
    ):
        expected.extend([
            "-" * 80,
            task,
            r"Time of vision tower and others is \d+\.\d{5} s for 1 images \(3 x 448 x 448\)",
            rf"LLM TTFT: \d+\.\d{{6}} s for {tokens} tokens",
            r"Decoding througput: \d+\.\d{6} tokens/s",
        ])
    assert re.fullmatch("\n".join(expected), "\n".join(report))
