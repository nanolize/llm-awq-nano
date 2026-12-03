import os
import runpy
import sys

import pytest
import torch
from PIL import Image
from transformers import (
    BertTokenizer,
    CLIPImageProcessor,
    CLIPVisionConfig,
    CLIPVisionModel,
    LlamaConfig,
    LlamaForCausalLM,
)
from transformers.modeling_utils import no_init_weights


@pytest.fixture
def launch(monkeypatch):
    monkeypatch.setenv("LANGUAGE", "C")
    saved = {
        key: os.environ.get(key)
        for key in ("CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF")
    }
    linear_reset = torch.nn.Linear.reset_parameters
    norm_reset = torch.nn.LayerNorm.reset_parameters
    init = torch.nn.init
    initializers = init.kaiming_uniform_, init.kaiming_normal_, init.uniform_, init.normal_

    def invoke(script, *arguments):
        path = f"tinychat/{script}.py"
        original = sys.argv
        try:
            sys.argv = [path, *arguments]
            with no_init_weights(False):
                runpy.run_path(path, run_name="__main__")
        finally:
            sys.argv = original
            init.kaiming_uniform_, init.kaiming_normal_, init.uniform_, init.normal_ = initializers
            torch.nn.Linear.reset_parameters = linear_reset
            torch.nn.LayerNorm.reset_parameters = norm_reset
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    return invoke


@pytest.fixture
def vila_checkpoint(tmp_path):
    # Both towers and the tokenizer live locally. An embedding-only language
    # model suffices for selecting a precision and loading input images.
    clip_path = tmp_path / "clip"
    vision = CLIPVisionConfig(
        hidden_size=64, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=1, image_size=8, patch_size=4,
    )
    CLIPVisionModel(vision).save_pretrained(clip_path)
    CLIPImageProcessor(
        size={"shortest_edge": 8}, crop_size={"height": 8, "width": 8},
    ).save_pretrained(clip_path)
    model_path = tmp_path / "vila"
    config = LlamaConfig(
        vocab_size=8, hidden_size=64, intermediate_size=64,
        num_hidden_layers=0, num_attention_heads=1, max_position_embeddings=32,
        mm_vision_tower=str(clip_path), mm_vision_select_layer=-1,
        mm_projector_type="identity", mm_hidden_size=64,
    )
    LlamaForCausalLM(config).save_pretrained(model_path)
    vocab = tmp_path / "vocab.txt"
    vocab.write_bytes(b"[UNK]\n<im_patch>\n")
    BertTokenizer(vocab_file=str(vocab)).save_pretrained(model_path)
    return str(model_path)


def test_vila_rejects_unknown_precision(vila_checkpoint, launch):
    with pytest.raises(NotImplementedError) as error:
        launch(
            "vila10_demo", "--device", "cpu", "--model-path", vila_checkpoint,
            "--image-file", "input.png", "--precision", "W8A8",
        )
    assert str(error.value) == "Precision W8A8 is not supported."


@pytest.mark.parametrize(
    ("separator", "valid_name", "options"),
    [(",", "green.png", []), ("::", "red,green.png", ["--im-sep", "::"])],
)
@pytest.mark.parametrize("missing_first", [False, True], ids=["missing-last", "missing-first"])
def test_vila_loads_each_image_using_the_selected_separator(
    vila_checkpoint, launch, tmp_path, separator, valid_name, options, missing_first,
):
    valid = tmp_path / valid_name
    Image.new("RGB", (2, 1), color=(255, 0, 0)).save(valid)
    missing = tmp_path / "absent.png"
    first, last = (missing, valid) if missing_first else (valid, missing)
    with pytest.raises(FileNotFoundError) as error:
        launch(
            "vila10_demo", "--device", "cpu", "--model-path", vila_checkpoint,
            "--precision", "W16A16", *options,
            "--image-file", f"{first}{separator}{last}",
        )
    assert error.value.filename == str(missing)


def test_vila_rejects_an_empty_image_separator(vila_checkpoint, launch):
    with pytest.raises(ValueError) as error:
        launch(
            "vila10_demo", "--device", "cpu", "--model-path", vila_checkpoint,
            "--precision", "W16A16", "--image-file", "frame.png", "--im-sep", "",
        )
    assert str(error.value) == "empty separator"


def option_declarations(help_text):
    return {
        line.strip().split("  ", 1)[0]
        for line in help_text.splitlines() if line.startswith("  -")
    }


def test_vila10_image_and_chat_options(launch, capsys):
    with pytest.raises(SystemExit) as error:
        launch("vila10_demo", "--help")
    assert error.value.code == 0
    assert option_declarations(capsys.readouterr().out) == {
        "-h, --help", "--model_type MODEL_TYPE", "--model-path MODEL_PATH",
        "--quant-path QUANT_PATH", "--precision PRECISION", "--image-file IMAGE_FILE",
        "--im-sep IM_SEP", "--device DEVICE", "--max_seq_len MAX_SEQ_LEN",
        "--single_round", "--vis-image", "--empty-prompt",
    }


@pytest.mark.parametrize("script", ["internvl_demo", "nvila_demo"])
def test_media_option_accepts_one_or_more_paths(script, launch, capsys):
    with pytest.raises(SystemExit) as error:
        launch(script, "--device", "cpu", "--media")
    assert error.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        f"{script}.py: error: argument --media: expected at least one argument"
    )
    for paths in (["frame.png"], ["frame.png", "clip.mp4"]):
        with pytest.raises(SystemExit) as unknown:
            launch(script, "--device", "cpu", "--media", *paths, "--single_round", "--task")
        assert unknown.value.code == 2
        assert capsys.readouterr().err.splitlines()[-1] == (
            f"{script}.py: error: unrecognized arguments: --task"
        )
    with pytest.raises(SystemExit) as help_exit:
        launch(script, "--help")
    assert help_exit.value.code == 0
    assert option_declarations(capsys.readouterr().out) == {
        "-h, --help", "--model_type MODEL_TYPE", "--model-path MODEL_PATH",
        "--quant_path QUANT_PATH", "--act_scale_path ACT_SCALE_PATH",
        "--media MEDIA [MEDIA ...]", "--device DEVICE", "--max_seq_len MAX_SEQ_LEN",
        "--single_round", "--vis-image", "--empty-prompt", "--flash_attn",
        "--chunk_prefilling", "--quant_llm", "--quant_VT", "--smooth_VT",
        "--all", "--fakequant_VT",
    }


def test_nvila_benchmark_task_and_model_options(launch, capsys):
    with pytest.raises(SystemExit) as error:
        launch("nvila_benchmark", "--help")
    assert error.value.code == 0
    assert option_declarations(capsys.readouterr().out) == {
        "-h, --help", "--model-path MODEL_PATH, -m MODEL_PATH",
        "--quant_path QUANT_PATH", "--conv-mode CONV_MODE, -c CONV_MODE",
        "--device DEVICE", "--act_scale_path ACT_SCALE_PATH", "--quant_llm",
        "--quant_VT", "--video_caption", "--video_QA", "--image_caption",
        "--image_QA", "--all", "--fakequant_VT", "--all_task",
        "--video_path VIDEO_PATH", "--image_path IMAGE_PATH", "--max_seq_len MAX_SEQ_LEN",
    }
