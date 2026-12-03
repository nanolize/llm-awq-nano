import argparse
import os

from lm_eval import evaluator, tasks
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import torch
from accelerate import dispatch_model, infer_auto_device_map, init_empty_weights, load_checkpoint_in_model
from accelerate.utils.modeling import get_balanced_memory

from awq.quantize.pre_quant import apply_awq, run_awq
from awq.quantize.quantizer import pseudo_quantize_model_weight, real_quantize_model_weight
from awq.evaluation import evaluate, place_checkpoint, select_devices


def _arguments():
    parser = argparse.ArgumentParser()
    add = parser.add_argument
    add("--model_path", help="path of the hf model")
    add("--dtype", choices=("float16", "bfloat16"), default="float16")
    add("--batch_size", type=int, default=1, help="batch size")
    add("--tasks")
    add("--output_path")
    add("--num_fewshot", type=int, default=0)
    add("--parallel", action="store_true", help="enable model parallelism")
    add("--max_memory", nargs="*", help=(
        "List of device_id:max_memory pairs to be parsed into a dictionary; Example: 0:10GiB "
        "1:10GiB cpu:30GiB; mode details here: https://huggingface.co/docs/accelerate/usage_guides/big_modeling"))
    add("--auto_parallel", action="store_true", help="automatically set parallel and batch_size")
    add("--w_bit", type=int)
    add("--q_group_size", type=int, default=-1)
    add("--no_zero_point", action="store_true", help="disable zero_point")
    add("--q_backend", choices=("fake", "real"), default="fake")
    add("--dump_quant", help="save quantized model")
    add("--dump_fake", help="save fake-quantized model")
    add("--load_quant", help="load quantized model")
    add("--run_awq", action="store_true", help="perform awq search process")
    add("--dump_awq", help="save the awq search results")
    add("--load_awq", help="load the awq search results")
    add("--vila-15", action="store_true", help="quantizing vila 1.5")
    add("--vila-20", action="store_true", help="quantizing or smoothing vila 2.0 (NVILA)")
    add("--smooth_scale", action="store_true", help="generate the act scale of visiontower")
    add("--media_path", nargs="+", help="The input video to get act scale for visiontower")
    add("--act_scale_path", help="Path to save act scale")
    return parser.parse_args()


def _mkdir_for(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _quantize(model, tokenizer, opts, config):
    if opts.run_awq and not opts.load_awq:
        assert opts.dump_awq, "Please save the awq results with --dump_awq"
        calibration = run_awq(model, tokenizer, opts.w_bit, config, n_samples=128, seqlen=512)
        _mkdir_for(opts.dump_awq)
        torch.save(calibration, opts.dump_awq)
        print("AWQ results saved at", opts.dump_awq)
        raise SystemExit(0)
    if opts.load_awq:
        print("Loading pre-computed AWQ results from", opts.load_awq)
        apply_awq(model, torch.load(opts.load_awq, map_location="cpu"))
    if opts.w_bit is None:
        return
    if opts.q_backend == "fake":
        assert opts.dump_quant is None, "Need to use real quantization to dump quantized weights"
        pseudo_quantize_model_weight(model, opts.w_bit, config)
        if opts.dump_fake:
            model.save_pretrained(opts.dump_fake)
            print("Pseudo-quantized models saved at", opts.dump_fake)
    else:
        real_quantize_model_weight(model, opts.w_bit, config)
        if opts.dump_quant:
            dest = opts.dump_quant
            if not dest.endswith("v2.pt"):
                print("[Info] Auto-change the dump_quant file name to *v2.pt")
                dest = dest.replace(".pt", "-v2.pt")
            _mkdir_for(dest)
            print(f"Saving the quantized model at {dest}...")
            torch.save(model.cpu().state_dict(), dest)
            raise SystemExit(0)


def _load(opts, quant, memory, legacy_vila):
    path = opts.model_path
    dtype = getattr(torch, opts.dtype)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found!")
    print(f"* Building model {path}")
    if legacy_vila:
        from llava.mm_utils import get_model_name_from_path
        from llava.model.builder import load_pretrained_model
        tokenizer, model, _, _ = load_pretrained_model(
            model_path=path, model_name=get_model_name_from_path(path), model_base=None, device="cpu", use_cache=False)
    else:
        config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        config.use_cache = False
        mpt = "mpt" in type(config).__name__.lower()
        tokenizer = AutoTokenizer.from_pretrained(
            config.tokenizer_name if mpt else path, trust_remote_code=True, **({} if mpt else {"use_fast": False}))
    placement = dict(no_split_module_classes=["OPTDecoderLayer", "LlamaDecoderLayer", "BloomBlock",
                                               "MPTBlock", "DecoderLayer"])
    if opts.load_quant:
        print("Loading pre-computed quantized weights...")
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(config=config, trust_remote_code=True, torch_dtype=dtype)
        real_quantize_model_weight(model, opts.w_bit, quant, init_only=True)
        model.tie_weights()
        if memory:
            placement["max_memory"] = memory
        devices = infer_auto_device_map(model, **placement)
        load_checkpoint_in_model(model, checkpoint=opts.load_quant, device_map=devices, offload_state_dict=True)
        model = place_checkpoint(model, devices)
        model.eval()
    else:
        if not legacy_vila:
            model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, config=config,
                                                         low_cpu_mem_usage=True, trust_remote_code=True)
        model.eval()
        _quantize(model, tokenizer, opts, quant)
        placement["max_memory"] = get_balanced_memory(model, memory or None)
        devices = infer_auto_device_map(model, **placement)
        model = dispatch_model(model, device_map=devices)
    return model, tokenizer


def main():
    opts = _arguments()
    assert (opts.act_scale_path is not None and len(opts.media_path) > 0) or not opts.smooth_scale
    path = opts.model_path.lower()
    legacy_vila = any(name in path for name in ("vila", "llava")) and not (opts.vila_15 or opts.vila_20)
    memory = {}
    for spec in opts.max_memory or ():
        device, capacity = spec.split(":")
        memory[int(device) if device.isdigit() else device] = capacity
    if opts.auto_parallel:
        select_devices(opts)
    quant = dict(zero_point=not opts.no_zero_point, q_group_size=opts.q_group_size)
    print("Quantization config:", quant)
    if opts.output_path is not None and os.path.exists(opts.output_path):
        print(f"Results {opts.output_path} already generated. Overwrite.")
    if opts.smooth_scale and opts.vila_20:
        if os.path.exists(opts.act_scale_path):
            print(f"Found existing Smooth Scales {opts.act_scale_path}, skip.")
        else:
            from awq.quantize import get_smooth_scale
            scales = get_smooth_scale(opts.model_path, opts.media_path)
            _mkdir_for(opts.act_scale_path)
            torch.save(scales, opts.act_scale_path)
            print(f"Save act scales at {opts.act_scale_path}")
            opts.model_path += "/llm"
        if opts.dump_awq is None and opts.dump_quant is None:
            raise SystemExit(None)
    if opts.dump_awq and os.path.exists(opts.dump_awq):
        print(f"Found existing AWQ results {opts.dump_awq}, exit.")
        raise SystemExit(None)
    model, tokenizer = _load(opts, quant, memory, legacy_vila)
    if opts.tasks is not None:
        evaluate(opts, model, tokenizer)


if __name__ == "__main__":
    main()
