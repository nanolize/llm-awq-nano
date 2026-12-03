import io
import os
import runpy
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout

import torch
from transformers import BertTokenizer, LlamaConfig, LlamaForCausalLM
from transformers.modeling_utils import no_init_weights


def scenario_split_checkpoint_with_one_misnamed_shard(tmp_path):
    model_dir = tmp_path / "model"
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    config = LlamaConfig(
        vocab_size=8, num_attention_heads=1, hidden_size=64,
        intermediate_size=64, num_hidden_layers=0, max_position_embeddings=32,
    )
    config.save_pretrained(model_dir)
    vocab = tmp_path / "vocab.txt"
    vocab.write_bytes(b"[UNK]\nhello\n")
    BertTokenizer(vocab_file=str(vocab)).save_pretrained(model_dir)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(41)
        model = LlamaForCausalLM(config)
    for name, weight in model.state_dict().items():
        filename = "head.weight" if name == "lm_head.weight" else name
        torch.save({name: weight}, shard_dir / f"{filename}.pt")

    program = "tinychat/demo.py"
    argv = sys.argv
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    dtype = torch.get_default_dtype()
    init = torch.nn.init
    initializers = init.kaiming_uniform_, init.kaiming_normal_, init.uniform_, init.normal_
    try:
        sys.argv = [
            program, "--device", "cpu", "--model_type", "llama", "--precision", "W4A16",
            "--dtype", "bfloat16", "--model_path", str(model_dir), "--mem_efficient_load",
            "--load_quant", str(shard_dir),
        ]
        # Record the checkpoint diagnostic independently of model-library logs.
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with warnings.catch_warnings(), no_init_weights(False):
                warnings.simplefilter("ignore")
                runpy.run_path(program, run_name="__main__")
    finally:
        sys.argv = argv
        init.kaiming_uniform_, init.kaiming_normal_, init.uniform_, init.normal_ = initializers
        torch.set_default_dtype(dtype)
        if devices is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = devices
