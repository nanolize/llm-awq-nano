import runpy
import sys

import torch


def scenario_nested_state_dict_and_training_progress(tmp_path):
    source = tmp_path / "training.pt"
    shards = tmp_path / "shards"
    torch.save(
        {
            "state_dict": {
                "norm.weight": torch.tensor([0.5, 1.25], device="cpu"),
                "proj.bias": torch.tensor([-3, 4], device="cpu"),
            },
            "progress": {"epoch": 3, "losses": [1.5, 0.75]},
        },
        source,
    )
    script = "tinychat/split_ckpt.py"
    previous_argv = sys.argv
    try:
        sys.argv = [script, "--input_path", str(source), "--output_path", str(shards)]
        runpy.run_path(script, run_name="__main__")
    finally:
        sys.argv = previous_argv

    model = torch.load(shards / "state_dict.pt", weights_only=True)
    return {
        "files": sorted(path.name for path in shards.iterdir()),
        "model": {
            key: {name: param.tolist() for name, param in state.items()}
            for key, state in model.items()
        },
        "progress": torch.load(shards / "progress.pt", weights_only=True),
    }
