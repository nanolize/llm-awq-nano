import runpy
import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models
from transformers import (
    CLIPImageProcessor,
    CLIPVisionConfig,
    CLIPVisionModel,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)


@pytest.fixture
def checkpoint(tmp_path):
    vision = tmp_path / "clip"
    vision_config = CLIPVisionConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=1,
        num_hidden_layers=0,
        image_size=4,
        patch_size=2,
    )
    CLIPVisionModel(vision_config).save_pretrained(vision)
    CLIPImageProcessor().save_pretrained(vision)

    path = tmp_path / "mini-vila" / "checkpoint-2"
    language_config = LlamaConfig(
        vocab_size=4,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=1,
        num_hidden_layers=0,
        max_position_embeddings=16,
        mm_vision_tower=str(vision),
        mm_hidden_size=8,
        mm_vision_select_layer=-1,
        mm_projector_type="identity",
    )
    LlamaForCausalLM(language_config).save_pretrained(path)
    vocabulary = {"<unk>": 0, "<s>": 1, "</s>": 2, "<im_patch>": 3}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>")),
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    )
    tokenizer.save_pretrained(path)
    return path


@pytest.fixture
def start_worker(checkpoint, tmp_path, monkeypatch):
    program = str(Path("tinychat/serve/model_worker.py").resolve())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))

    def start(*arguments):
        saved = sys.argv, sys.stdout, sys.stderr
        search_path = sys.path.copy()
        try:
            sys.argv = [
                program,
                "--device", "cpu",
                "--model-path", str(checkpoint) + "/",
                "--controller-address", "offline://pool/primary",
                *arguments,
            ]
            runpy.run_path(program, run_name="__main__")
        finally:
            sys.argv, sys.stdout, sys.stderr = saved
            sys.path[:] = search_path

    return start


@pytest.mark.parametrize(
    ("arguments", "model_name"),
    [
        (["--precision", "W16A16"], "mini-vila_checkpoint-2"),
        (["--model-name", "vision-chat", "--multi-modal"], "vision-chat-4bit-AWQ"),
    ],
)
def test_loaded_worker_registers_with_configured_controller(
    start_worker, checkpoint, arguments, model_name, caplog, capsys
):
    # With no transformer blocks the checkpoint has no block weights to pack.
    # The unsupported controller scheme stops registration before any network I/O.
    with pytest.raises(ValueError) as failure:
        start_worker("--quant-path", str(checkpoint / "model.safetensors"), *arguments)
    assert str(failure.value) == (
        "No connection adapters were found for 'offline://pool/primary/register_worker'"
    )

    captured = capsys.readouterr()
    output = "\n".join([captured.out, captured.err, *caplog.messages])
    assert f"Loading the model {model_name} on worker " in output
    warning = (
        "Multimodal mode is automatically detected with model name, "
        "please make sure `llava` is included in the model path."
    )
    assert (warning in output) == ("--multi-modal" in arguments)


def test_worker_reports_unsupported_precision(start_worker):
    with pytest.raises(NotImplementedError) as failure:
        start_worker("--precision", "W8A8", "--no-register")
    assert str(failure.value) == "Precision W8A8 is not supported."
