import io
import json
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


def make_checkpoint(path):
    llm = path / "llm"
    clip = path / "clip"
    text_config = LlamaConfig(
        vocab_size=8, hidden_size=64, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=1, max_position_embeddings=128,
    )
    LlamaForCausalLM(text_config).save_pretrained(llm)
    vocab = llm / "vocab.txt"
    vocab.write_bytes(b"[UNK]\n<im_patch>\n")
    BertTokenizer(vocab_file=str(vocab)).save_pretrained(llm)
    vision_config = CLIPVisionConfig(
        hidden_size=64, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=1, image_size=16, patch_size=8,
    )
    CLIPVisionModel(vision_config).save_pretrained(clip)
    CLIPImageProcessor(
        size={"shortest_edge": 16}, crop_size={"height": 16, "width": 16},
    ).save_pretrained(clip)
    config = {
        "model_type": "llava_llama",
        "llm_cfg": str(llm),
        "vision_tower_cfg": str(clip),
        "mm_projector_cfg": "identity",
        "hidden_size": 64,
        # Pad the 2-by-1 and 1-by-2 RGB images to squares so CLIP can
        # distinguish the three color channels from the spatial dimensions.
        "image_aspect_ratio": "pad",
        "mm_vision_select_layer": -2,
        "mm_vision_select_feature": "patch",
    }
    (path / "config.json").write_bytes(json.dumps(config).encode("utf-8"))


@pytest.fixture
def chat(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("The language model's attention cache requires CUDA")
    torch.cuda.init()
    model = tmp_path / "vila"
    make_checkpoint(model)
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    Image.new("RGB", (2, 1), color="red").save(first)
    Image.new("RGB", (1, 2), color="blue").save(second)
    program = "tinychat/vila15_demo.py"

    def invoke(text, *options):
        argv, stdin = sys.argv, sys.stdin
        devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        linear_reset = torch.nn.Linear.reset_parameters
        norm_reset = torch.nn.LayerNorm.reset_parameters
        init = torch.nn.init
        initializers = init.kaiming_uniform_, init.kaiming_normal_, init.uniform_, init.normal_
        try:
            sys.stdin = io.StringIO(text)
            sys.argv = [
                program, "--model-path", str(model), "--precision", "W16A16",
                "--device", "cuda:0", "--image-file", f"{first}|{second}",
                "--im-sep", "|", *options,
            ]
            with no_init_weights(False):
                runpy.run_path(program, run_name="__main__")
        finally:
            sys.argv, sys.stdin = argv, stdin
            init.kaiming_uniform_, init.kaiming_normal_, init.uniform_, init.normal_ = initializers
            torch.nn.Linear.reset_parameters = linear_reset
            torch.nn.LayerNorm.reset_parameters = norm_reset
            if devices is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = devices

    return invoke


def test_vila15_blank_first_question_exits_without_stats(chat, capsys):
    chat("\n")
    assert capsys.readouterr().out.endswith("=" * 50 + "\nUSER: " + "-" * 50 + "\nEXIT...\n")


def test_vila15_two_images_one_explicit_placeholder(chat, capsys):
    with pytest.raises(AssertionError):
        chat("Describe <image>\n", "--empty-prompt", "--chunk_prefilling")
    assert capsys.readouterr().out.endswith("=" * 50 + "\nInput: " + "-" * 50 + "\n")
