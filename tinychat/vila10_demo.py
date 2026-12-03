if not __package__ and __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
from tinychat.chat_runtime import vila_chat, visual_args

os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def main(args):
    vila_chat(args, split_llm=False)


if __name__ == "__main__":
    main(visual_args("vila10"))
