if not __package__ and __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
from tinychat.chat_runtime import media_chat, visual_args

os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def download_model_file(repo_id: str = "Efficient-Large-Model/NVILA-AWQ", filename: str = None,
                        local_dir: str = "./hf_cache", force_download: bool = False) -> str:
    from huggingface_hub import hf_hub_download
    os.makedirs(local_dir, exist_ok=True)
    path = os.path.join(local_dir, filename)
    if not os.path.exists(path) or force_download:
        print(f"Downloading {filename} from {repo_id}...")
        hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir, force_download=force_download,
                        resume_download=True, local_dir_use_symlinks=False)
        print(f"File saved to: {path}")
    return path


def main(args):
    media_chat(args, False, download_model_file)


if __name__ == "__main__":
    main(visual_args("nvila"))
