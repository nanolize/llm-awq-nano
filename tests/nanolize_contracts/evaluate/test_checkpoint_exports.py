import json
import runpy
import sys

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="AWQ searches and exports on CUDA")


def save_checkpoint(path, row_pattern, width=64, score_sample=False):
    tokenizer = Tokenizer(WordLevel({"unknown": 0, "sample": 1}, unk_token="unknown"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="unknown").save_pretrained(path)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=2, hidden_size=width, intermediate_size=width, num_hidden_layers=1,
        num_attention_heads=1, num_key_value_heads=1, bos_token_id=0, eos_token_id=0,
    ))
    row = torch.tensor(row_pattern).repeat(width // len(row_pattern))
    with torch.no_grad():
        for weight in model.parameters():
            if weight.shape == (width, width):
                weight.copy_(row.expand(width, width))
            else:
                weight.fill_(1)
        if score_sample:
            layer = model.model.layers[0]
            layer.mlp.down_proj.weight.zero_()
            output = layer.self_attn.o_proj.weight
            output.zero_()
            output[::2, :2] = torch.tensor([15 / 128, 1 / 128])
            head = model.get_output_embeddings().weight
            head.zero_()
            head[1, :2] = torch.tensor([-1.0, 1.0])
    model.save_pretrained(path)


def run_cli(model, *options, group_size=32, memory="cpu:64MiB"):
    previous = sys.argv
    sys.argv = [
        "awq/entry.py", "--model_path", str(model), "--w_bit", "4", "--q_group_size", str(group_size),
        "--max_memory", memory, *map(str, options),
    ]
    try:
        runpy.run_module("awq.entry", run_name="__main__")
    finally:
        sys.argv = previous


def test_calibrate_one_decoder_block(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets-cache"))
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    model = tmp_path / "model"
    # Both endpoints are exactly representable on the 4-bit grid.
    save_checkpoint(model, [-1 / 128, 14 / 128])
    corpus = tmp_path / "mit-han-lab" / "pile-val-backup"
    corpus.mkdir(parents=True)
    record = json.dumps({"text": " ".join(["sample"] * 512)})
    (corpus / "validation.jsonl").write_bytes((record + "\n").encode("utf-8"))
    cache = tmp_path / "calibrations" / "small.pt"
    with pytest.raises(SystemExit) as stop:
        run_cli(model, "--run_awq", "--dump_awq", cache)
    assert stop.value.code == 0
    assert f"AWQ results saved at {cache}" in capsys.readouterr().out.splitlines()

    result = torch.load(cache, map_location="cpu", weights_only=True)
    assert set(result) == {"scale", "clip"}
    prefix = "model.layers.0."
    expected_scalings = {
        prefix + "input_layernorm": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
        prefix + "self_attn.v_proj": ("self_attn.o_proj",),
        prefix + "post_attention_layernorm": ("mlp.gate_proj", "mlp.up_proj"),
        prefix + "mlp.up_proj": ("mlp.down_proj",),
    }
    assert len(result["scale"]) == len(expected_scalings)
    assert {source for source, _, _ in result["scale"]} == set(expected_scalings)
    for source, targets, values in result["scale"]:
        assert tuple(targets) == tuple(prefix + name for name in expected_scalings[source])
        torch.testing.assert_close(values, torch.ones(64, dtype=torch.float16), atol=1e-4, rtol=1e-4)

    clip_names = {"self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}
    assert len(result["clip"]) == len(clip_names)
    assert {name for name, _ in result["clip"]} == {prefix + name for name in clip_names}
    for _, maximum in result["clip"]:
        torch.testing.assert_close(
            maximum, torch.full((64, 2, 1), 14 / 128, dtype=torch.float16), atol=1e-5, rtol=1e-4,
        )


@pytest.mark.parametrize("group_size", [32, 128], ids=["small_export", "packed_inference"])
def test_apply_cached_calibration_export_and_reload(tmp_path, capsys, monkeypatch, group_size):
    width = 2 * group_size
    score_sample = group_size == 128
    if score_sample:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets-cache"))
        monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    model = tmp_path / "model"
    save_checkpoint(model, [-1.0, -5 / 64, 3 / 128, 7 / 16], width, score_sample)
    prefix = "model.layers.0."
    projection = prefix + "self_attn.v_proj"
    norm = prefix + "input_layernorm"
    cache = tmp_path / "calibration.pt"
    torch.save({
        "scale": [(norm, (projection,), torch.full((width,), 2.0))],
        "clip": [(projection, torch.ones(width, 2, 1))],
    }, cache)

    fake = tmp_path / "simulated"
    run_cli(model, "--run_awq", "--load_awq", cache, "--q_backend", "fake", "--dump_fake", fake,
            group_size=group_size)
    messages = capsys.readouterr().out.splitlines()
    assert f"Loading pre-computed AWQ results from {cache}" in messages
    assert f"Pseudo-quantized models saved at {fake}" in messages
    weights = LlamaForCausalLM.from_pretrained(fake, torch_dtype=torch.float16).state_dict()
    torch.testing.assert_close(
        weights[norm + ".weight"], torch.full((width,), 0.5, dtype=torch.float16), atol=1e-4, rtol=1e-4,
    )
    row = torch.tensor([-1.0, -0.125, 0.0, 0.875], dtype=torch.float16)
    torch.testing.assert_close(weights[projection + ".weight"], row.repeat(width, width // 4),
                               atol=1e-4, rtol=1e-4)

    requested = tmp_path / "export" / "model.pt"
    packed = requested.with_name("model-v2.pt")
    with pytest.raises(SystemExit) as stop:
        run_cli(model, "--load_awq", cache, "--q_backend", "real", "--dump_quant", requested,
                group_size=group_size)
    assert stop.value.code == 0
    messages = capsys.readouterr().out.splitlines()
    assert "[Info] Auto-change the dump_quant file name to *v2.pt" in messages
    assert f"Saving the quantized model at {packed}..." in messages
    assert not requested.exists()
    state = torch.load(packed, map_location="cpu", weights_only=True)
    assert projection + ".weight" not in state
    nibbles = torch.tensor([0, 0x7777, -0x7778, -1], dtype=torch.int16)
    torch.testing.assert_close(state[projection + ".qweight"], nibbles.repeat(width // 4, width // 4),
                               rtol=0, atol=0)
    scales = torch.zeros(8 if score_sample else 32, width, dtype=torch.float16)
    scales[:2].fill_(0.125)
    torch.testing.assert_close(state[projection + ".scales"], scales, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(state[projection + ".scaled_zeros"], -8 * scales, atol=1e-5, rtol=1e-4)

    # A separate config/tokenizer directory has no floating-point checkpoint to fall back to.
    architecture = tmp_path / "architecture"
    LlamaConfig.from_pretrained(model).save_pretrained(architecture)
    PreTrainedTokenizerFast.from_pretrained(model).save_pretrained(architecture)
    tasks = ()
    memory = "cpu:64MiB"
    if score_sample:
        corpus = tmp_path / "wikitext"
        corpus.mkdir()
        (corpus / "README.md").write_bytes(
            b"---\nconfigs:\n- config_name: wikitext-2-raw-v1\n"
            b"  data_files:\n  - split: test\n    path: test.jsonl\n---\n"
        )
        record = json.dumps({"text": " ".join(["sample"] * 2048)})
        (corpus / "test.jsonl").write_bytes((record + "\n").encode("utf-8"))
        tasks = ("--tasks", "wikitext")
        memory = "0:64MiB"
    run_cli(architecture, "--load_quant", packed, *tasks, group_size=group_size, memory=memory)
    lines = capsys.readouterr().out.splitlines()
    assert "Loading pre-computed quantized weights..." in lines
    if score_sample:
        # The packed value projection gives -8 on every token. Attention then
        # cancels the residual on even channels, so the head scores sample at
        # sqrt(2) and unknown at zero. Dropping the projection gives a tie.
        assert float(lines[-1]) == pytest.approx(1.24315, rel=2e-3)
