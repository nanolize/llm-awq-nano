import argparse
import os


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    from transformers import AutoConfig, AutoTokenizer, AwqConfig
    from huggingface_hub import HfApi

    cli = argparse.ArgumentParser()
    cli.add_argument("--model_path", required=True, help="path of the original hf model")
    cli.add_argument("--quantized_model_path", required=True, help="path of the quantized AWQ model")
    cli.add_argument("--quantized_model_hub_path", required=True,
                     help="path of the quantized AWQ model to push on the Hub")
    cli.add_argument("--w_bit", type=int, default=4)
    cli.add_argument("--q_group_size", type=int, default=128)
    cli.add_argument("--no_zero_point", action="store_true")
    opts = cli.parse_args()
    config = AutoConfig.from_pretrained(opts.model_path)
    config.quantization_config = AwqConfig(
        bits=opts.w_bit, group_size=opts.q_group_size, zero_point=not opts.no_zero_point,
        version="gemv", backend="llm-awq",
    )
    tokenizer = AutoTokenizer.from_pretrained(opts.model_path)
    for obj in (config, tokenizer):
        obj.push_to_hub(opts.quantized_model_hub_path)
    HfApi().upload_file(repo_type="model", repo_id=opts.quantized_model_hub_path,
                        path_or_fileobj=opts.quantized_model_path, path_in_repo="pytorch_model.bin")


if __name__ == "__main__":
    main()
