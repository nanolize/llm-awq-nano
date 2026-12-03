if not __package__ and __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import os

from tinychat.chat_runtime import LINE, chat_options, fuse_attention, skip_initialization

os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def stream_output(output_stream):
    import numpy as np
    print("ASSISTANT: ", end="", flush=True)
    cursor = 0
    for event in output_stream:
        words = event["text"].strip().split(" ")
        boundary = len(words) - 1
        if boundary > cursor:
            print(*words[cursor:boundary], end=" ", flush=True)
            cursor = boundary
    print(*words[cursor:], flush=True)
    timing = event.get("timing")
    if timing is not None:
        print(LINE, "Speed of Inference", "-" * 50, sep="\n")
        print("TTFT : {:.3f} s for {} tokens".format(timing["context_time"], timing["context_tokens"]))
        print("Speed of Generation : {:.2f} ms/token".format(1000 * np.average(timing["generation_time_list"])))
        print(LINE)
        total_tokens = timing["total_tokens"]
    return " ".join(words), total_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", default="LLaMa", help="type of the model")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--model_path", help="path to the model")
    parser.add_argument("--precision", default="W4A16", help="compute precision")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--q_group_size", default=128, type=int)
    parser.add_argument("--load_quant", help="path to the pre-quanted 4-bit weights")
    parser.add_argument("--max_seq_len", default=2048, type=int, help="maximum sequence length for kv cache")
    parser.add_argument("--max_batch_size", default=1, type=int, help="maximum batch size for kv cache")
    parser.add_argument("--mem_efficient_load", action="store_true", help="enable mem_efficient_load mod")
    chat_options(parser, True)
    args = parser.parse_args()
    family = args.model_type.lower()
    assert family in ("llama", "falcon", "mpt", "qwen"), "We only support llama & falcon & mpt now"
    assert args.precision in ("W4A16", "W16A16"), "We only support W4A16/W16A16 now"

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, modeling_utils
    from tinychat.utils import constants
    from tinychat.utils.conversation_utils import generation_parameters
    from tinychat.utils.prompt_templates import get_prompter, get_stop_token_ids
    from tinychat.utils.tune import device_warmup
    from tinychat.utils.load_quant import load_awq_llama_fast, load_awq_model

    sampling = generation_parameters(n_predict=1024, n_vocab=32000, top_k=40, temp=.70)
    constants.max_seq_len, constants.max_batch_size = args.max_seq_len, args.max_batch_size
    constants.mem_efficient_load = args.mem_efficient_load
    if args.mem_efficient_load:
        print("=" * 80, "[Info] You have activated mem_efficient_load mode.\n       Less on-chip memory will be consumed when loading the model.\n       However, the loading process will take more time.", "=" * 80, sep="\n")

    from tinychat import models
    from tinychat.stream_generators import StreamGenerator
    skip_initialization(layers=False)
    path, device = args.model_path, args.device
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    if "mpt" in type(config).__name__.lower():
        tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name, trust_remote_code=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False, trust_remote_code=True)
    dtype = getattr(torch, args.dtype)
    modeling_utils._init_weights = False
    torch.set_default_dtype(dtype)
    constructor = {"llama": models.LlamaForCausalLM, "qwen": models.Qwen2ForCausalLM,
                   "mpt": models.MPTForCausalLM, "falcon": models.FalconForCausalLM}[family]
    quantized = args.precision == "W4A16"
    llama_like = family in ("qwen", "llama")
    if quantized:
        loader = load_awq_llama_fast if llama_like else load_awq_model
        network = loader(constructor(config).to(dtype), args.load_quant, 4, args.q_group_size, device)
    else:
        weights = AutoModelForCausalLM.from_pretrained(path, config=config, torch_dtype=dtype, trust_remote_code=True)
        network = constructor(config).to(dtype).to(device)
        network.load_state_dict(weights.state_dict())
        del weights
    device_warmup(device)
    if quantized and llama_like:
        fuse_attention(network, device, args.flash_attn)
    warm = torch.randint(0, 1000, (1, 512), dtype=torch.int, device="cuda:0")
    network(warm, 0, quant=quantized)
    template = get_prompter(args.model_type, path, args.max_seq_len <= 1024)
    stops = get_stop_token_ids(args.model_type, path)
    position = 0
    print(LINE)
    while True:
        message = input("USER: ")
        if not message:
            print("EXIT...")
            return
        template.insert_prompt(message)
        stream = StreamGenerator(network, tokenizer, template.model_input, position, sampling, device=device,
                                 stop_token_ids=stops, chunk_prefilling=args.chunk_prefilling, quant_llm=quantized)
        reply, length = stream_output(stream)
        if args.chunk_prefilling:
            position += length
        if not args.single_round and args.max_seq_len > 512:
            template.update_template(reply, args.chunk_prefilling)


if __name__ == "__main__":
    main()
