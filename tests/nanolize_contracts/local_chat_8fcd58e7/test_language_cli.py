import os
import runpy
import sys

import pytest
import torch
from transformers import BertTokenizer, LlamaConfig
from transformers.modeling_utils import no_init_weights


@pytest.fixture
def launch(monkeypatch):
    monkeypatch.setenv("LANGUAGE", "C")
    previous_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    previous_dtype = torch.get_default_dtype()
    init = torch.nn.init
    initializers = init.kaiming_uniform_, init.kaiming_normal_, init.uniform_, init.normal_

    def invoke(script, *arguments):
        path = f"tinychat/{script}.py"
        original = sys.argv
        try:
            sys.argv = [path, *arguments]
            runpy.run_path(path, run_name="__main__")
        finally:
            sys.argv = original

    try:
        # The CLIs change the weight-initialization policy while loading.
        # Preserve the incoming policy without changing it at launch.
        with no_init_weights(False):
            yield invoke
    finally:
        init.kaiming_uniform_, init.kaiming_normal_, init.uniform_, init.normal_ = initializers
        torch.set_default_dtype(previous_dtype)
        if previous_devices is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous_devices


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--model_type", "bert"], "We only support llama & falcon & mpt now"),
        (["--model_type", "QwEn", "--precision", "int8"], "We only support W4A16/W16A16 now"),
    ],
)
def test_demo_rejects_unsupported_models_and_precisions(launch, options, message):
    with pytest.raises(AssertionError) as error:
        launch("demo", "--device", "cpu", *options)
    assert str(error.value) == message


@pytest.mark.parametrize(
    ("script", "specific_options"),
    [
        ("demo", {
            "--dtype {float16,bfloat16}", "--device DEVICE", "--load_quant LOAD_QUANT",
            "--mem_efficient_load", "--single_round",
        }),
        ("benchmark", {
            "--verbose", "--context_length CONTEXT_LENGTH [CONTEXT_LENGTH ...]",
            "--question_length QUESTION_LENGTH [QUESTION_LENGTH ...]",
        }),
    ],
)
def test_language_program_help(launch, capsys, script, specific_options):
    with pytest.raises(SystemExit) as error:
        launch(script, "--help")
    assert error.value.code == 0
    options = {
        line.strip().split("  ", 1)[0]
        for line in capsys.readouterr().out.splitlines() if line.startswith("  -")
    }
    assert options == specific_options | {
        "-h, --help", "--model_type MODEL_TYPE", "--model_path MODEL_PATH",
        "--precision PRECISION", "--q_group_size Q_GROUP_SIZE",
        "--max_batch_size MAX_BATCH_SIZE", "--max_seq_len MAX_SEQ_LEN",
        "--flash_attn", "--chunk_prefilling",
    }


def test_demo_dtype_choices(launch, capsys):
    with pytest.raises(SystemExit) as error:
        launch("demo", "--device", "cpu", "--dtype", "float32")
    assert error.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "demo.py: error: argument --dtype: invalid choice: 'float32' "
        "(choose from 'float16', 'bfloat16')"
    )


def test_demo_split_checkpoint_and_single_checkpoint(launch, tmp_path, capsys):
    # A tokenizer and an embedding-only Llama configuration are enough to
    # exercise the loader on CPU, including the empty split-directory case.
    vocab = tmp_path / "vocab.txt"
    vocab.write_bytes(b"[UNK]\nhello\n")
    BertTokenizer(vocab_file=str(vocab)).save_pretrained(tmp_path)
    LlamaConfig(
        num_hidden_layers=0, num_attention_heads=1, hidden_size=64,
        intermediate_size=64, vocab_size=8, max_position_embeddings=32,
    ).save_pretrained(tmp_path)
    split = tmp_path / "split"
    split.mkdir()
    missing = tmp_path / "missing-v2.pt"
    arguments = [
        "--model_type", "LLaMa", "--device", "cpu", "--precision", "W4A16",
        "--model_path", str(tmp_path), "--load_quant",
    ]
    with pytest.raises(AssertionError) as error:
        launch("demo", *arguments, str(missing), "--mem_efficient_load")
    assert str(error.value) == (
        "You are in mem_efficient_load mode. \n Please set --load_quant the path "
        "to the folder containing all checkpoint files."
    )
    banner = "\n".join([
        "=" * 80,
        "[Info] You have activated mem_efficient_load mode.",
        "       Less on-chip memory will be consumed when loading the model.",
        "       However, the loading process will take more time.",
        "=" * 80,
    ])
    assert banner in capsys.readouterr().out

    with pytest.raises(AssertionError) as error:
        launch("demo", *arguments, str(split), "--mem_efficient_load")
    assert str(error.value) == (
        "The number of checkpoint files do not match the model. \n "
        "Model has 3 keys, while finding 0 checkpoint files in the folder."
    )
    assert banner in capsys.readouterr().out

    with pytest.raises(FileNotFoundError) as error:
        launch("demo", *arguments, str(missing))
    assert error.value.filename == str(missing)
    assert banner not in capsys.readouterr().out


def test_chunk_benchmark_needs_question_length(launch):
    with pytest.raises(AssertionError) as error:
        launch("benchmark", "--chunk_prefilling", "--context_length", "1")
    assert str(error.value) == (
        "If you want to benchmark chunk prefilling, you need specify "
        "the question length and context length"
    )


def test_chunk_benchmark_rejects_two_unpairable_lists(launch):
    with pytest.raises(ValueError) as error:
        launch(
            "benchmark", "--chunk_prefilling", "--context_length", "1", "2", "3",
            "--question_length", "1", "2",
        )
    assert str(error.value) == (
        "The number of items in the question_length and context_length "
        "is expected to be either one or equal!"
    )
