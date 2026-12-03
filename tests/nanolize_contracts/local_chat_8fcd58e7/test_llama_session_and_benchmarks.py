import io
import os
import re
import runpy
import sys

import pytest
import torch
from transformers import BertTokenizer, LlamaConfig, LlamaForCausalLM
from transformers.modeling_utils import no_init_weights


@pytest.fixture
def checkpoint(tmp_path):
    # Leave room in the vocabulary for the CLI's random warm-up tokens.
    path = tmp_path / "vicuna"
    config = LlamaConfig(
        vocab_size=1000, hidden_size=64, intermediate_size=64,
        num_attention_heads=1, num_hidden_layers=0, max_position_embeddings=2048,
    )
    model = LlamaForCausalLM(config)
    vocab = tmp_path / "vocab.txt"
    vocab.write_bytes(b"[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ngreen\ntea\n")
    tokenizer = BertTokenizer(vocab_file=str(vocab), eos_token="[SEP]")
    # Every encoded question ends in [SEP]. The checkpoint gives just one
    # token appreciable probability at each step: green, tea, then end.
    with torch.no_grad():
        inputs = model.get_input_embeddings().weight
        outputs = model.get_output_embeddings().weight
        inputs.zero_()
        outputs.zero_()
        for slot, (current, following) in enumerate([
            ("[SEP]", "green"), ("green", "tea"), ("tea", "[SEP]"),
        ]):
            inputs[tokenizer.convert_tokens_to_ids(current), slot] = 1
            outputs[tokenizer.convert_tokens_to_ids(following), slot] = 64
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


@pytest.fixture
def launch():
    if not torch.cuda.is_available():
        pytest.skip("The inference and benchmark programs require CUDA")
    saved_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    saved_dtype = torch.get_default_dtype()
    init = torch.nn.init
    initializers = init.kaiming_uniform_, init.kaiming_normal_, init.uniform_, init.normal_

    def invoke(script, *arguments, conversation=""):
        path = f"tinychat/{script}.py"
        saved_argv, saved_stdin = sys.argv, sys.stdin
        try:
            sys.argv = [path, *arguments]
            sys.stdin = io.StringIO(conversation)
            with torch.random.fork_rng(devices=[0]), no_init_weights(False):
                torch.manual_seed(17)
                runpy.run_path(path, run_name="__main__")
        finally:
            sys.argv, sys.stdin = saved_argv, saved_stdin
            init.kaiming_uniform_, init.kaiming_normal_, init.uniform_, init.normal_ = initializers
            torch.set_default_dtype(saved_dtype)
            if saved_devices is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = saved_devices

    return invoke


def test_two_chunked_turns_then_empty_line(launch, checkpoint, capsys):
    launch(
        "demo", "--model_type", "llama", "--model_path", checkpoint,
        "--precision", "W16A16", "--device", "cuda:0", "--max_seq_len", "1024",
        "--chunk_prefilling", conversation="hi\nagain\n\n",
    )
    output = capsys.readouterr().out
    prefix, prompt, transcript = output.partition("USER: ")
    assert prefix.endswith("=" * 50 + "\n")
    assert prompt == "USER: "
    transcript = prompt + transcript
    transcript = re.sub(r"TTFT : \d+\.\d{3} s", "TTFT : <time> s", transcript)
    transcript = re.sub(
        r"Speed of Generation : \d+\.\d{2} ms/token",
        "Speed of Generation : <time> ms/token", transcript,
    )
    expected = []
    for context_tokens in (36, 6):
        expected.extend([
            "USER: ASSISTANT: green tea", "=" * 50, "Speed of Inference", "-" * 50,
            f"TTFT : <time> s for {context_tokens} tokens",
            "Speed of Generation : <time> ms/token", "=" * 50,
        ])
    expected.append("USER: EXIT...")
    assert transcript == "\n".join(expected) + "\n"


def test_prefill_and_decode_report(launch, checkpoint, capsys):
    launch(
        "benchmark", "--model_type", "llama", "--model_path", checkpoint,
        "--precision", "W16A16", "--context_length", "1",
    )
    report = capsys.readouterr().out
    seconds = r"\d+\.\d{5}"
    pattern = (
        "huggingface ckpt loaded\n" + "-" * 80 + "\nContext length: 1\n"
        + rf"Time To First Token: {seconds} s\.\n"
        + rf"Decoding throughput: {seconds} token/s\.\n"
        + "-" * 80 + "\n"
    )
    assert re.search(pattern + r"\Z", report)


def test_chunk_benchmark_reuses_one_question_length(launch, checkpoint, capsys):
    launch(
        "benchmark", "--model_type", "llama", "--model_path", checkpoint,
        "--precision", "W16A16", "--chunk_prefilling",
        "--context_length", "1", "4", "--question_length", "1",
    )
    report = capsys.readouterr().out
    _, found, rows = report.partition("huggingface ckpt loaded\n")
    assert found == "huggingface ckpt loaded\n"
    rows = re.sub(
        r"Time To First Token of this round: \d+\.\d{5} s\.",
        "Time To First Token of this round: <time> s.", rows,
    )
    expected = []
    for history in (1, 4):
        expected.extend([
            "-" * 80, f"History length: {history} ; Question length: 1",
            "Time To First Token of this round: <time> s.", "-" * 80,
        ])
    assert rows.splitlines() == expected
