import runpy
import sys
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import LlamaConfig, PreTrainedTokenizerFast


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The VILA worker requires CUDA")
def test_vila_worker_rejects_a_language_only_checkpoint(tmp_path, monkeypatch, caplog, capsys):
    program = str(Path("tinychat/serve/model_worker_new.py").resolve())
    path = tmp_path / "mini-vila"
    LlamaConfig(
        vocab_size=2,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=1,
        num_hidden_layers=1,
    ).save_pretrained(path)
    vocabulary = {"<unk>": 0, "<im_patch>": 1}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>")),
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(path / "llm")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    saved = sys.argv, sys.stdout, sys.stderr
    search_path = sys.path.copy()
    try:
        sys.argv = [
            program,
            "--host", "localhost",
            "--port", "0",
            "--worker-address", "offline://worker",
            "--controller-address", "offline://controller",
            "--model-type", "LLaMa",
            "--model-path", str(path),
            "--model-name", "mini-vision",
            "--quant-path", str(path / "model-v2.pt"),
            "--precision", "W4A16",
            "--device", "cuda",
            "--limit-model-concurrency", "1",
            "--stream-interval", "2",
            "--multi-modal",
            "--no-register",
        ]
        with pytest.raises(ValueError) as failure:
            runpy.run_path(program, run_name="__main__")
    finally:
        sys.argv, sys.stdout, sys.stderr = saved
        sys.path[:] = search_path

    assert str(failure.value) == (
        "`llm_cfg` `mm_projector_cfg` `vision_tower_cfg` not found in the config."
    )
    captured = capsys.readouterr()
    output = "\n".join([captured.out, captured.err, *caplog.messages])
    assert "Loading the model mini-vision-4bit-AWQ on worker " in output
    assert (
        "Multimodal mode is automatically detected with model name, "
        "please make sure `llava` is included in the model path."
    ) in output
