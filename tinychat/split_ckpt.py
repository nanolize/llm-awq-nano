import argparse
import os
import re
from pathlib import Path

import torch


def split(ckpt_path, out_folder_path):
    folder = Path(out_folder_path)
    folder.mkdir(exist_ok=True, parents=True)
    state = torch.load(ckpt_path)
    for name, tensor in state.items():
        torch.save({name: tensor}, folder / (name + ".pt"))
    print(f"Finished splitting the original checkpoint into {len(state)} shards.")


def ckpt_folder_reader(ckpt_folder_path):
    for filename in os.listdir(ckpt_folder_path):
        if filename.endswith(".pt"):
            print(filename)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--input_path", help="Path to the original checkpoint (ends with *.pt)")
    cli.add_argument("--output_path", help="Folder to store the splitted checkpoint shards")
    opts = cli.parse_args()
    assert opts.input_path is not None, "Please specify the path to the original checkpoint."
    destination = opts.output_path
    if destination is None:
        destination = re.sub(r"\.pt$", "", opts.input_path)
    split(opts.input_path, destination)


if __name__ == "__main__":
    main()
