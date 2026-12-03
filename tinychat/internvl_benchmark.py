if not __package__ and __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import os

from tinychat.chat_runtime import fuse_attention, skip_initialization

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def main() -> None:
    options = argparse.ArgumentParser()
    options.add_argument("--model-path", "-m", default="/home/yuming/workspace/qwen/models/nvila-internal-8b-v1")
    options.add_argument("--quant_path", default="/PATH/TO/QUANT")
    options.add_argument("--conv-mode", "-c", default="auto")
    options.add_argument("--device", default="cuda:0")
    options.add_argument("--act_scale_path", default="/PATH/TO/SCALE")
    for flag in ("quant_llm", "quant_VT", "video_caption", "video_QA", "image_caption", "image_QA"):
        options.add_argument("--" + flag, action="store_true")
    options.add_argument("--all", action="store_true", help="Whether to quantize visiontower and llm, and test all 4 tasks")
    options.add_argument("--fakequant_VT", action="store_true", help="Use fake quant or real quant for VisionTower")
    options.add_argument("--all_task", action="store_true", help="Whether to test all 4 tasks")
    options.add_argument("--video_path", default="../figures/nvila_demo_video.mp4")
    options.add_argument("--image_path", default="../figures/vila-logo.jpg")
    options.add_argument("--max_seq_len", type=int, default=8192)
    args = options.parse_args()

    from llava import conversation
    from llava.media import Image, Video
    import torch
    from transformers import AutoConfig, modeling_utils
    from tinychat.utils import constants
    skip_initialization(layers=False)
    constants.max_seq_len = args.max_seq_len
    modeling_utils._init_weights = False
    from tinychat.models import InternVL3

    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    config.resume_path = args.model_path
    network = InternVL3(config).half()
    network.language_model.eval()
    if args.quant_llm or args.all:
        from awq.quantize.quantizer import real_quantize_model_weight
        from tinychat.modules import make_fused_mlp
        language = network.language_model
        real_quantize_model_weight(language, w_bit=4, q_config={"q_group_size": 128, "zero_point": True}, init_only=True)
        fuse_attention(language, "cuda", True)
        make_fused_mlp(language)
        network = network.to("cuda")
    network = network.to(args.device)
    if args.quant_VT or args.all:
        from tinychat.modules import QuantInternVisionEncoder
        vision = network.vision_model
        vision.encoder = torch.compile(QuantInternVisionEncoder(vision.encoder))
    network = network.cuda().eval()
    tasks = [
        ("Video_Caption", args.video_caption, Video, args.video_path, "Elaborate on the visual and narrative elements of the video in detail."),
        ("Video_QA", args.video_QA, Video, args.video_path, "What is the person in the video doing? Select the option that best describes their action: A. Folding paper B. Playing computer games C. Sleeping."),
        ("Image_Caption", args.image_caption, Image, args.image_path, "Describe the image in detail."),
        ("Image_QA", args.image_QA, Image, args.image_path, "What does the text in the image say? Choose the option that best matches: A. VILA B. AIIV C. ALIV."),
    ]
    for title, selected, media_class, path, question in tasks:
        if selected or args.all_task or args.all:
            print("-" * 80, title, sep="\n")
            conversation.default_conversation = conversation.conv_templates[args.conv_mode].copy()
            with torch.no_grad():
                network.benchmark([media_class(path), question], args.quant_llm)


if __name__ == "__main__":
    main()
