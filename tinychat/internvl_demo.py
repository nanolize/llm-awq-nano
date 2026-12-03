if not __package__ and __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
from tinychat.chat_runtime import media_chat, visual_args

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def tune_intern_patch_embedding(vision_model, device):
    import torch
    conv = vision_model.embeddings.patch_embedding.to(device)
    inputs = torch.randn(1, conv.in_channels, 336, 336).to(device=device, dtype=conv.weight.dtype)
    for _ in range(100):
        conv(inputs)


def main(args):
    media_chat(args, True)


if __name__ == "__main__":
    main(visual_args("internvl3"))
