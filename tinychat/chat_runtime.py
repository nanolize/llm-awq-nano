import argparse
import os

MODEL = "/data/llm/checkpoints/llava/llava-v1.5-7b"
QUANT = MODEL + "-w4-g128-awq.pt"
CHUNK_HELP = "If used, in context stage, the history tokens will not be recalculated, greatly speeding up the calculation"
SINGLE_HELP = "whether to memorize previous conversations"
LINE = "=" * 50


def chat_options(parser, chunk):
    parser.add_argument("--single_round", action="store_true", help=SINGLE_HELP)
    if chunk:
        parser.add_argument("--flash_attn", action="store_true", help="whether to use flash attention")
        parser.add_argument("--chunk_prefilling", action="store_true", help=CHUNK_HELP)


def visual_args(family):
    modern = family in ("nvila", "internvl3")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", default="LLaMa", help="type of the model")
    parser.add_argument("--model-path", default=MODEL)
    parser.add_argument("--quant_path" if modern else "--quant-path", default=QUANT)
    if modern:
        parser.add_argument("--act_scale_path", default="/PATH/TO/SCALE")
        parser.add_argument("--media", nargs="+", help="Multi-modal input (Video or image path)")
    else:
        parser.add_argument("--precision", default="W4A16", help="compute precision")
        parser.add_argument("--image-file", default="https://llava.hliu.cc/file=/nobackup/haotian/code/LLaVA/llava/serve/examples/extreme_ironing.jpg")
        parser.add_argument("--im-sep", default=",")
    parser.add_argument("--device", default="cuda:0" if family == "nvila" else "cuda")
    parser.add_argument("--max_seq_len", type=int, default=4098 if family == "internvl3" else 2048)
    parser.add_argument("--single_round", action="store_true", help=SINGLE_HELP)
    parser.add_argument("--vis-image", action="store_true", help="whether to visualize the image while chatting")
    parser.add_argument("--empty-prompt", action="store_true", help="whether to use empty prompt template")
    if family != "vila10":
        parser.add_argument("--flash_attn", action="store_true", help="whether to use flash attention")
        parser.add_argument("--chunk_prefilling", action="store_true", help=CHUNK_HELP)
    if modern:
        for flag in ("quant_llm", "quant_VT", "smooth_VT", "all"):
            parser.add_argument("--" + flag, action="store_true")
        parser.add_argument("--fakequant_VT", action="store_true", help="Use fake quant or real quant for VisionTower")
    return parser.parse_args()


def skip_initialization(layers=True):
    import torch
    if layers:
        from tinychat.utils.log_utils import disable_torch_init
        disable_torch_init()
    for initializer in ("kaiming_uniform_", "kaiming_normal_", "uniform_", "normal_"):
        setattr(torch.nn.init, initializer, lambda *args, **kwargs: None)


def fuse_attention(model, device, flash=False):
    from tinychat.modules import make_quant_attn, make_quant_norm
    if flash:
        make_quant_attn(model, device, flash)
    else:
        make_quant_attn(model, device)
    make_quant_norm(model)


def load_vila(model_path, quant_path, precision, device, split_llm, flash=None, serving=False):
    from transformers import AutoConfig, AutoTokenizer
    from tinychat.utils import constants

    # Load the backend before Transformers resolves the checkpoint's model type.
    if split_llm:
        from tinychat.models.vila_llama import VilaLlamaForCausalLM as model_class
    else:
        from tinychat.models.llava_llama import LlavaLlamaForCausalLM as model_class
    skip_initialization()
    weights = os.path.join(model_path, "llm") if split_llm else model_path
    tokenizer = AutoTokenizer.from_pretrained(weights, use_fast=False)
    def set_patch_id():
        ids = tokenizer.convert_tokens_to_ids([constants.LLAVA_DEFAULT_IMAGE_PATCH_TOKEN])
        constants.LLAVA_DEFAULT_IMAGE_PATCH_TOKEN_IDX = ids[0]

    set_patch_id()
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if split_llm:
        network = model_class(config).half()
        set_patch_id()
        tower = network.get_vision_tower()
        language = network.llm
    else:
        config.min_max_range_path = os.path.join(model_path, "emb_min_max.pt")
        network = model_class(config, device).half()
        tower = network.get_model().vision_tower
        if not tower.is_loaded:
            tower.load_model()
        language = network
    if serving or not split_llm:
        tower = tower.half()
    if precision == "W16A16":
        from accelerate import load_checkpoint_and_dispatch
        from tqdm import tqdm
        for _ in tqdm(range(1), desc="Loading checkpoint shards"):
            language = load_checkpoint_and_dispatch(
                language, weights, no_split_module_classes=["OPTDecoderLayer", "LlamaDecoderLayer", "BloomBlock",
                                                           "MPTBlock", "DecoderLayer", "CLIPEncoderLayer"]).to(device)
    elif precision == "W4A16":
        from tinychat.utils.load_quant import load_awq_model
        language = load_awq_model(language, quant_path, 4, 128, device)
        if flash is not None:
            print("Enabling flash-attention!" if flash else "Disabling flash-attention!")
        fuse_attention(language, device, flash)
    else:
        raise NotImplementedError(f"Precision {precision} is not supported.")

    if split_llm:
        network.llm = language
        network = network.to(device)
        if serving and precision == "W16A16":
            network.eval()
    else:
        network = language.to(device) if precision == "W4A16" else language
    return network, tokenizer, tower


def prepare_images(images, processor, config, device):
    import torch
    from tinychat.utils.llava_image_processing import process_images
    pixels = process_images(images, processor, config)
    if type(pixels) is list:
        return [item.to(device, dtype=torch.float16) for item in pixels]
    return pixels.to(device, dtype=torch.float16)


def show_images(args, paths):
    if args.vis_image:
        from tinychat.utils.llava_image_processing import vis_images
        print(LINE)
        print("Input Image:")
        vis_images(paths)


def visual_chat(args, model, first_prompt, generate):
    from tinychat.utils.conversation_utils import TimeStats, stream_output
    from tinychat.utils.prompt_templates import get_prompter, get_stop_token_ids
    template = get_prompter(args.model_type, args.model_path, args.max_seq_len <= 1024, args.empty_prompt)
    stops = get_stop_token_ids(args.model_type, args.model_path)
    model.eval()
    stats = TimeStats()
    chunk = getattr(args, "chunk_prefilling", False)
    position = 0
    first = True
    while True:
        print(LINE)
        question = input("Input: " if args.empty_prompt else "USER: ")
        print("-" * 50)
        if not question:
            print("EXIT...")
            stats.show()
            return
        template.insert_prompt(first_prompt(question) if first else question)
        stream = generate(template.model_input, position, stops, first or not chunk)
        print("Generated: " if args.empty_prompt else "ASSISTANT: ", end="", flush=True)
        reply, tokens = stream_output(stream, stats) if first else stream_output(stream)
        if chunk:
            position += tokens
        if not args.single_round and args.max_seq_len > 512:
            template.update_template(reply, chunk)
        first = False


def vila_chat(args, split_llm):
    from tinychat.utils import constants
    from tinychat.utils.conversation_utils import gen_params
    from tinychat.utils.llava_image_processing import load_images
    from tinychat.utils.prompt_templates import get_image_token
    from tinychat.utils.tune import device_warmup, tune_llava_patch_embedding
    from tinychat.stream_generators.llava_stream_gen import LlavaStreamGenerator

    network, tokenizer, tower = load_vila(args.model_path, args.quant_path, args.precision, args.device, split_llm,
                                        getattr(args, "flash_attn", None))
    paths = args.image_file.split(args.im_sep)
    images = load_images(paths)
    show_images(args, paths)
    pixels = prepare_images(images, tower.image_processor, network.config, args.device)
    device_warmup(args.device)
    tune_llava_patch_embedding(tower, device=args.device)

    def prepend_images(question):
        marker = constants.LLAVA_DEFAULT_IM_TOKEN_PLACE_HOLDER
        token = get_image_token(network, args.model_path)
        if marker in question:
            assert question.count(marker) == len(paths)
            return question.replace(marker, token)
        return token * len(paths) + question

    def generate(prompt, position, stops, send_images):
        nonlocal pixels
        if not send_images:
            pixels = None
        return LlavaStreamGenerator(network, tokenizer, prompt, position, gen_params,
                                    image_tensor=pixels, device=args.device,
                                    stop_token_ids=stops, chunk_prefilling=getattr(args, "chunk_prefilling", False))

    visual_chat(args, network, prepend_images, generate)


def media_chat(args, intern, fetch=None):
    from llava.media import Image, Video
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from tinychat.utils import constants
    from tinychat.utils.conversation_utils import gen_params
    from tinychat.utils.tune import device_warmup, tune_llava_patch_embedding

    skip_initialization()
    constants.max_seq_len = args.max_seq_len
    from tinychat.models.qwen2 import Qwen2ForCausalLM
    path = args.model_path
    quant = args.quant_llm or args.all
    if intern:
        from tinychat.models import InternVL3
        from tinychat.stream_generators.internvl_stream_gen import InternVLStreamGenerator as stream
        config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        config.resume_path = path
        if quant:
            network = InternVL3.from_pretrained(path, config=config)
        else:
            language = Qwen2ForCausalLM.from_pretrained(path).cpu()
            tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False, trust_remote_code=True)
            language.resize_token_embeddings(len(tokenizer))
            network = InternVL3(config, language_model=language)
    else:
        from tinychat.models.nvila_qwen2 import NVILAQwen2
        from tinychat.stream_generators.NVILA_stream_gen import NVILAStreamGenerator as stream
        config = AutoConfig.from_pretrained(path)
        config.resume_path = path
        network = NVILAQwen2(config, not quant)
    network = network.half()
    if args.smooth_VT or args.all:
        from awq.quantize import smooth_lm
        if fetch:
            args.act_scale_path = fetch(filename=args.act_scale_path)
        smooth_lm(network.vision_tower, torch.load(args.act_scale_path), 0.3)
    if quant:
        from tinychat.utils.load_quant import load_awq_model
        if fetch:
            args.quant_path = fetch(filename=args.quant_path)
        language = network if intern else Qwen2ForCausalLM(network.llm_cfg).half()
        language = load_awq_model(language, args.quant_path, 4, 128, args.device)
        fuse_attention(language, args.device, True)
        language.cpu()
        if intern:
            network = language
        else:
            network.llm = language
        language.resize_token_embeddings(len(network.tokenizer))

    if args.quant_VT or args.all:
        if intern:
            from tinychat.modules import QuantInternVisionEncoder
            vision = network.vision_model
            vision.encoder = QuantInternVisionEncoder(vision.encoder)
        else:
            vision = network.vision_tower.vision_tower.vision_model
            if args.fakequant_VT:
                from awq.quantize import fake_quant
                fake_quant(vision.encoder)
            else:
                from tinychat.modules import QuantSiglipEncoder
                vision.encoder = QuantSiglipEncoder(vision.encoder)
    network = network.cuda().eval()
    device_warmup(args.device)
    if not intern:
        tune_llava_patch_embedding(network.vision_tower, device=args.device)
    inputs = []
    marker = None
    for filename in args.media or ():
        if filename.endswith((".jpg", ".jpeg", ".png")):
            inputs.append(Image(filename))
            marker = "<image>"
        elif filename.endswith((".mp4", ".mkv", ".webm")):
            inputs.append(Video(filename))
            marker = "<vila/video>"
        else:
            raise ValueError(f"Unsupported media type: {filename}")
    show_images(args, args.media)
    count = len(inputs)
    media, layout = network.prepare_media([{"from": "human", "value": inputs}])

    def prepend_media(question):
        if marker is None or marker in question:
            return question
        if intern and marker == "<vila/video>":
            return "".join(f"Frame{i}: <image>\n" for i in range(1, len(layout) + 1)) + question
        return marker * count + question

    def generate(prompt, position, stops, send_media):
        nonlocal media, layout
        if not send_media:
            media = layout = None
        return stream(network, gen_params, prompt, media, layout, position, device=args.device,
                      stop_token_ids=stops, chunk_prefilling=args.chunk_prefilling, quant_llm=quant)

    visual_chat(args, network, prepend_media, generate)
