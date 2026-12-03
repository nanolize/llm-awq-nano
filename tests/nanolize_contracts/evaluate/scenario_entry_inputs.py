import os
import runpy
import sys


def run_cli(*options):
    previous = sys.argv
    sys.argv = ["awq/entry.py", *options]
    try:
        runpy.run_module("awq.entry", run_name="__main__")
    finally:
        sys.argv = previous


def scenario_empty_model_path():
    run_cli("--model_path", "")


def scenario_memory_budget_without_a_device_id():
    run_cli("--model_path", "model", "--max_memory", "8GiB")


def scenario_smoothing_without_a_scale_destination():
    run_cli("--model_path", "NVILA", "--vila-20", "--smooth_scale", "--media_path", "clip.mp4")


def scenario_real_export_with_both_smooth_and_awq_caches(tmp_path):
    previous = os.getcwd()
    try:
        os.chdir(tmp_path)
        (tmp_path / "vision.pt").touch()
        (tmp_path / "search.pt").touch()
        run_cli(
            "--model_path", "NVILA", "--vila-20", "--smooth_scale",
            "--media_path", "clip.mp4", "--act_scale_path", "vision.pt",
            "--run_awq", "--dump_awq", "search.pt",
            "--w_bit", "4", "--q_backend", "real", "--dump_quant", "packed.pt",
        )
    finally:
        os.chdir(previous)
