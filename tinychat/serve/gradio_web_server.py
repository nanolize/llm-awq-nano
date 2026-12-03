# Copyright 2023 Haotian Liu (LLaVA).
# SPDX-License-Identifier: Apache-2.0
if not __package__ and __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import time

from tinychat.utils.log_utils import build_logger, moderation_msg, server_error_msg, violates_moderation

logger = build_logger("gradio_web_server", "gradio_web_server.log")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int)
    parser.add_argument("--controller-url", default="http://localhost:21001")
    parser.add_argument("--concurrency-count", type=int, default=10)
    parser.add_argument("--model-list-mode", choices=("once", "reload"), default="once")
    for switch in ("share", "moderate", "embed"):
        parser.add_argument("--" + switch, action="store_true")
    parser.add_argument("--auto-pad-image-token", action="store_true",
                        help="Automatically pad <image> token to the before of the prompt if no user inputs.")
    args = parser.parse_args()

import gradio as gr
import requests

from tinychat.serve.llava_conv import SeparatorStyle, conv_templates, get_conversation
from tinychat.utils.constants import AUTO_FILL_IM_TOKEN_HOLDER, LLAVA_DEFAULT_IMAGE_TOKEN, LLAVA_DEFAULT_IM_TOKEN_PLACE_HOLDER

LOGDIR = "."
IMAGE_TOKEN_VIS = r"**\<image\>**"
headers = {"User-Agent": "TinyChat AWQ Chatbot"}
no_change_btn, enable_btn, disable_btn = (gr.Button.update(**options) for options in ({}, {"interactive": True}, {"interactive": False}))


def _buttons(button):
    return (button, button)


def get_conv_log_filename():
    return str(Path(LOGDIR) / f"{datetime.datetime.now():%Y-%m-%d}-conv.json")


def get_model_list():
    refresh = requests.post(f"{args.controller_url}/refresh_all_workers")
    assert refresh.status_code == 200
    names = requests.post(f"{args.controller_url}/list_models").json()["models"]
    ranks = {"vicuna-13b": "aaaaaaa", "koala-13b": "aaaaaab"}
    names.sort(key=lambda name: ranks.get(name, name))
    logger.info(f"Models: {names}")
    return names


def load_demo(url_params, prompt_style_btn, request: gr.Request):
    logger.info(f"load_demo. ip: {request.client.host}. params: {url_params}")
    config = {"visible": True}
    if url_params.get("model") in models:
        config["value"] = url_params["model"]
    return get_conversation(prompt_style_btn), gr.Dropdown.update(**config)


def load_demo_refresh_model_list(prompt_style_btn, request: gr.Request):
    logger.info(f"load_demo. ip: {request.client.host}")
    choices = get_model_list()
    return get_conversation(prompt_style_btn), gr.Dropdown.update(choices=choices, value=next(iter(choices), ""))


def regenerate(state, image_process_mode, request: gr.Request):
    logger.info(f"regenerate. ip: {request.client.host}")
    message = state.messages[-2]
    if isinstance(message[1], (list, tuple)):
        message[1] = tuple(message[1][:2]) + (image_process_mode,)
    state.messages[-1][1] = None
    state.skip_next = False
    return state, state.to_gradio_chatbot(), "", *_buttons(disable_btn)


def change_prompt_style(state, prompt_style_btn, request: gr.Request):
    return state if prompt_style_btn == state.version else get_conversation(prompt_style_btn)


def clear_text_history(state, prompt_style_btn, request: gr.Request):
    fresh = get_conversation(prompt_style_btn)
    return fresh, fresh.to_gradio_chatbot()


def clear_history(prompt_style_btn, request: gr.Request):
    logger.info(f"clear_history. ip: {request.client.host}")
    return *clear_text_history(None, prompt_style_btn, request), "", None, None, None, None, *_buttons(disable_btn)


def _example_state(*images, video=None, style="default"):
    return get_conversation(style), *images, *(None,) * (3 - len(images)), video, style


def clear_after_click_example_1_video(videobox, textbox):
    return _example_state(video=videobox)


def clear_after_click_example_1_image(imagebox, textbox):
    return _example_state(imagebox)


def clear_after_click_example_2_image(imagebox, imagebox_2, textbox):
    return _example_state(imagebox, imagebox_2)


def clear_after_click_example_3_image(imagebox, imagebox_2, imagebox_3, textbox):
    return _example_state(imagebox, imagebox_2, imagebox_3)


def clear_after_click_example_3_image_icl(imagebox, imagebox_2, imagebox_3, textbox):
    return _example_state(imagebox, imagebox_2, imagebox_3, style="no-sys")


def _frames(path):
    import cv2
    from PIL import Image
    reader = cv2.VideoCapture(path)
    try:
        length = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(length // 8, 1)
        print("duration:", length / reader.get(cv2.CAP_PROP_FPS), "frames:", length, "intervals:", stride)
        for index in range(stride * 8):
            ok, frame = reader.read()
            if not ok:
                break
            if index % stride == 0:
                yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        reader.release()


def add_images(state, imagebox, imagebox_2, imagebox_3, videobox, image_process_mode, request: gr.Request):
    if state.image_loaded:
        return state
    frames = [None] if videobox is None else list(_frames(videobox))
    if videobox is not None:
        logger.info(f"Got videobox: {videobox}.")
    logger.info(f"add_image. ip: {request.client.host}.")
    slots = [imagebox, imagebox_2, imagebox_3, *frames]
    logger.info(f"image_list: {slots}")
    images = [image for image in slots if image is not None]
    token = AUTO_FILL_IM_TOKEN_HOLDER if args.auto_pad_image_token or len(images) == 1 else ""
    for image in images:
        state.append_message(None, (token, image, image_process_mode))
        state.append_message(None, None)
    logger.info(f"im_count {len(images)}. ip: {request.client.host}.")
    state.image_loaded = True
    return state


def _turn(state, content):
    state.append_message(state.roles[0], content)
    state.append_message(state.roles[1], None)
    state.skip_next = False


def add_text_only(state, text, request: gr.Request):
    logger.info(f"add_text_only. ip: {request.client.host}. len: {len(text)}")
    if args.moderate and violates_moderation(text):
        state.skip_next = True
        return state, moderation_msg, *_buttons(no_change_btn)
    _turn(state, text[:1536])
    return state, "", *_buttons(disable_btn)


def add_text(state, text, image, image_process_mode, prompt_style_btn, request: gr.Request):
    logger.info(f"add_text. ip: {request.client.host}. len: {len(text)}")
    notice = None
    if not text and image is None:
        notice = ""
    elif args.moderate and violates_moderation(text):
        notice = moderation_msg
    if notice is not None:
        state.skip_next = True
        return state, state.to_gradio_chatbot(), notice, None, *_buttons(no_change_btn)
    content = text[:1536]
    if image is not None:
        caption = text[:1200]
        content = (caption if "<image>" in caption else caption + "\n<image>", image, image_process_mode)
        if state.get_images(return_pil=True):
            state = get_conversation(prompt_style_btn)
    _turn(state, content)
    return state, state.to_gradio_chatbot(), "", None, *_buttons(disable_btn)


def _model_style(name):
    key = name.lower()
    if "llava" in key:
        if "llama-2" in key:
            return "llava_llama_2"
        if "v1" not in key and "mpt" in key:
            return "mpt"
        version = "v1" if "v1" in key else "v0"
        tagged = "mmtag" in key or ("plain" in key and "finetune" not in key)
        return version + "_mmtag" if tagged else "llava_" + version
    if "mpt" in name:
        return "mpt_text"
    return "llama_2" if "llama-2" in name else "vicuna_v1"


def _screen(state, button, mark_images=False):
    rows = state.to_gradio_chatbot()
    if mark_images and rows:
        rows[0][0] = rows[0][0].replace(LLAVA_DEFAULT_IM_TOKEN_PLACE_HOLDER, IMAGE_TOKEN_VIS)
    return state, rows, *_buttons(button)


def _archive_images(images):
    hashes = []
    for img in images:
        digest = hashlib.md5(img.tobytes()).hexdigest()
        hashes.append(digest)
        folder = Path(LOGDIR, "serve_images", f"{datetime.datetime.now():%Y-%m-%d}")
        file = folder / (digest + ".jpg")
        if not file.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            img.save(file)
    return hashes


def _image_prompt(prompt, count):
    auto, manual = AUTO_FILL_IM_TOKEN_HOLDER, LLAVA_DEFAULT_IM_TOKEN_PLACE_HOLDER
    counts = prompt.count(auto), prompt.count(manual)
    if counts == (count, 0):
        return prompt.replace(auto, LLAVA_DEFAULT_IMAGE_TOKEN)
    if counts in ((count, count), (0, count)):
        return prompt.replace(auto, "").replace(manual, LLAVA_DEFAULT_IMAGE_TOKEN)
    return None


def http_bot(state, model_selector, temperature, top_p, max_new_tokens, prompt_style_btn, request: gr.Request):
    ip = request.client.host
    logger.info(f"http_bot. ip: {ip}")
    started = time.time()
    if state.skip_next:
        yield _screen(state, no_change_btn)
        return
    if len(state.messages) - state.offset == 2:
        first = state.messages[-2][1]
        style = "no-sys" if prompt_style_btn == "no-sys" else _model_style(model_selector)
        state = conv_templates[style].copy()
        _turn(state, first)
    address = requests.post(f"{args.controller_url}/get_worker_address", json=dict(model=model_selector)).json()["address"]
    logger.info(f"model_name: {model_selector}, worker_addr: {address}")
    answer = state.messages[-1]
    if not address:
        answer[1] = server_error_msg
        yield _screen(state, enable_btn)
        return

    prompt = state.get_prompt()
    digests = _archive_images(state.get_images(return_pil=True))
    images = state.get_images()
    if not images:
        answer[1] = "**NO INPUT IMAGE RECEIVED BY THE SERVER. PLEASE CHECK YOUR INTERNET CONNECTION AND REFRESH THE PAGE.**"
    else:
        prompt = _image_prompt(prompt, len(images))
        if prompt is None:
            answer[1] = "**IMAGE NUM MISMATCHES IMAGE TOKEN PLACEHOLDER. PLEASE CHECK YOUR INPUT AND REFRESH THE PAGE.**"
    if not images or prompt is None:
        yield _screen(state, enable_btn)
        return
    stop = state.sep if state.sep_style in (SeparatorStyle.SINGLE, SeparatorStyle.MPT) else state.sep2
    payload = dict(model=model_selector, prompt=prompt, temperature=float(temperature), top_p=float(top_p),
                   max_new_tokens=min(1536, int(max_new_tokens)), stop=stop, images=f"List of {len(images)} images: {digests}")
    logger.info(f"==== request ====\n{payload}")
    payload["images"] = images
    answer[1] = "▌"
    yield _screen(state, disable_btn, True)
    try:
        reply = requests.post(f"{address}/worker_generate_stream", json=payload, stream=True, headers=headers, timeout=10)
        for line in reply.iter_lines(decode_unicode=False, delimiter=b"\0"):
            if not line:
                continue
            event = json.loads(line)
            if event["error_code"]:
                answer[1] = "{} (error_code: {})".format(event["text"], event["error_code"])
                yield _screen(state, enable_btn, True)
                return
            answer[1] = event["text"][len(prompt):].strip() + "▌"
            yield _screen(state, disable_btn, True)
            time.sleep(.03)
    except requests.exceptions.RequestException:
        answer[1] = server_error_msg
        yield _screen(state, enable_btn)
        return
    answer[1] = answer[1][:-1]
    yield _screen(state, enable_btn, True)
    finished = round(time.time(), 4)
    logger.info(answer[1])
    record = dict(tstamp=finished, type="chat", model=model_selector, start=round(started, 4), finish=finished,
                  state=state.dict(), images=digests, ip=ip)
    with open(get_conv_log_filename(), "a") as log:
        print(json.dumps(record), file=log)


TITLE = r"""
# VILA: On Pre-training for Visual Language Models
[\[Paper\]](https://arxiv.org/abs/2312.07533)  [\[Github\]](https://github.com/NVlabs/VILA)
### Powered by [TinyChat](https://github.com/mit-han-lab/llm-awq/tree/main/tinychat) with 4-bit [AWQ](https://arxiv.org/abs/2306.00978).
"""
FOOTER = (
    """### Terms of Use
By using this service, users are required to agree to the following terms:
The service is a research preview intended for non-commercial use only. It only provides limited safety measures and may generate offensive content. It must not be used for any illegal, harmful, violent, racist, or sexual purposes. The service may collect user dialogue data for future research.
Please click the "Flag" button if you get any inappropriate answer! We will collect those to keep improving our moderator.
For an optimal experience, please use desktop computers for this demo, as mobile devices may compromise its quality.""",
    """### License
The service is a research preview intended for non-commercial use only, subject to the model [License](https://github.com/facebookresearch/llama/blob/main/MODEL_CARD.md) of LLaMA, [Terms of Use](https://openai.com/policies/terms-of-use) of the data generated by OpenAI, and [Privacy Practices](https://chrome.google.com/webstore/detail/sharegpt-share-your-chatg/daiacboceoaocpibfodeljbdfacokfjb) of ShareGPT. Please contact us if you find any potential violation.""",
    """### Acknowledgement
This demo is inspired by [LLaVA](https://github.com/haotian-liu/LLaVA). We thank LLaVA for providing an elegant way to build the Gradio Web UI.""",
)


def _examples(state, images, video, textbox, style):
    base = Path(__file__).resolve().parent / "examples"

    def show(label, files, question, components, callback):
        example = [str(base / file) for file in files] + [question]
        gr.Examples(examples=[example], label=label, inputs=[*components, textbox],
                    fn=callback, outputs=[state, *images, video, style], run_on_click=True)

    show("Video Example", ["video/qZDF__7LNKc.4.mp4"], "Elaborate on the visual and narrative elements of the video in detail.",
         [video], clear_after_click_example_1_video)
    singles = [
        ("pedestrain.png", "What is the person in the center of the image doing?"),
        ("car_repair.png", "What is the brand of the silver car in the image?"),
        ("CPR.jpg", "What are the people doing in this image?"),
        ("Wall_fissure.png", "What are the likely service needed for this building?"),
        ("animal_blocking.png", "What is unusual in this image?"),
        ("windmill_people.png", "Can you describe what is happening?"),
    ]
    for i in range(0, len(singles), 2):
        with gr.Row(equal_height=True):
            for j in (i, i + 1):
                file, question = singles[j]
                with gr.Column(scale=1, min_width=50):
                    show(f"Image Example {j + 1}", [file], "<image> " + question, images[:1], clear_after_click_example_1_image)
    multiple = [
        (["climate_change/climate_change_1.png", "climate_change/climate_change_2.png"],
         "<image> <image> What is the implication of temperature based on this image?"),
        ([f"palms/palm{i}.png" for i in (1, 2, 3)], "8:15am: <image> 12:45pm: <image> 16:00pm: <image> When did I have lunch and what did I eat for lunch?"),
        ([f"golf/Golfman{i}.png" for i in (1, 2, 3)], "<image> <image> <image> What happens to the man after hitting the ball? And why does it happen?"),
    ]
    for i, (files, question) in enumerate(multiple, 1):
        callback = clear_after_click_example_2_image if len(files) == 2 else clear_after_click_example_3_image
        show(f"Multi-image Example {i}", files, question, images[:len(files)], callback)
    icl = [
        ("icl-logo", ["google.webp", "apple.jpg", "nvidia.png"], "<image> is famous for its search engine. <image> is famous for Mac and iPhone. <image> "),
        ("icl-building", ["csail_building.jpeg", "Toronto_Tower.jpeg", "Golden_State_Bridge.jpeg"], "<image> Boston. <image> Toronto. <image> "),
        ("arts", ["sunflowers.jpg", "the_persistence_of_memory.png", "impression_sunrise.png"], "<image> Vincent Van Gogh. <image> Salvador Dalí. <image>"),
    ]
    for i, (folder, files, question) in enumerate(icl, 1):
        show(f"In-context Learning Example {i} (Please switch the prompt style to 'no-sys')",
             [f"{folder}/{file}" for file in files], question, images, clear_after_click_example_3_image_icl)


def build_demo(embed_mode):
    with gr.Blocks(title="VILA on TinyChat", css="#buttons button {min-width:min(120px,100%)}", theme=gr.themes.Default()) as ui:
        state = gr.State()
        if not embed_mode:
            gr.Markdown(TITLE)
        with gr.Row():
            with gr.Column(scale=8):
                with gr.Row():
                    images = [gr.Image(type="pil") for _ in range(3)]
                    video = gr.Video(label="1 video = 8 frames")
                processing = gr.Radio(["Crop", "Resize", "Pad", "Default"], value="Default",
                                      label="Preprocess for non-square image", visible=False)
                with gr.Row():
                    with gr.Column(scale=5):
                        textbox = gr.Textbox(show_label=False, placeholder="Enter text and press ENTER", container=False)
                    buttons = []
                    for title in ("Send", "🗑️  Clear", "🔄  Retry"):
                        with gr.Column(scale=1, min_width=100):
                            buttons.append(gr.Button(title, variant="primary", interactive=title == "Send"))
                    submit, clear, retry = buttons
                gr.Markdown("### *** Before changing the current images, uploading new images or switching the prompt style, please click the clear button.")
                chat = gr.Chatbot(elem_id="chatbot", label="TinyChat Assistant", height=550)
            with gr.Column(scale=4):
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1, min_width=50):
                        model = gr.Dropdown(choices=models, value=next(iter(models), ""), label="Model", interactive=True,
                                            show_label=True, container=False)
                    with gr.Column(scale=1, min_width=50):
                        style = gr.Radio(["default", "no-sys"], label="Prompt style", value="default", interactive=True)
                _examples(state, images, video, textbox, style)
                with gr.Accordion("Parameters", open=False):
                    params = [gr.Slider(minimum=0, maximum=maximum, value=value, step=step, label=label, interactive=True)
                              for label, maximum, value, step in (("Temperature", 1.0, .2, .1), ("Top P", 1.0, 1.0, .1),
                                                                   ("Max output tokens", 1024, 512, 64))]
        if not embed_mode:
            for section in FOOTER:
                gr.Markdown(section)
        url = gr.JSON(visible=False)
        widgets = [retry, clear]
        bot_args = [state, model, *params, style]
        out = [state, chat, *widgets]
        retry.click(regenerate, [state, processing], [state, chat, textbox, *widgets], queue=False).then(http_bot, bot_args, out)
        style.change(change_prompt_style, [state, style], [state], queue=False)
        clear.click(clear_history, [style], [state, chat, textbox, *images, video, *widgets], queue=False)
        for action in (textbox.submit, submit.click):
            event = action(clear_text_history, [state, style], [state, chat], queue=False)
            event = event.then(add_images, [state, *images, video, processing], [state], queue=False)
            event = event.then(add_text_only, [state, textbox], [state, textbox, *widgets], queue=False)
            event.then(http_bot, bot_args, out)
        if args.model_list_mode == "once":
            ui.load(load_demo, [url, style], [state, model], queue=False,
                    _js="() => { const params = Object.fromEntries(new URLSearchParams(window.location.search)); console.log(params); return params; }")
        elif args.model_list_mode == "reload":
            ui.load(load_demo_refresh_model_list, [style], [state, model], queue=False)
        else:
            raise ValueError(f"Unknown model list mode: {args.model_list_mode}")
    return ui


if __name__ == "__main__":
    logger.info(f"args: {args}")
    models = get_model_list()
    logger.info(args)
    build_demo(args.embed).queue(concurrency_count=args.concurrency_count, api_open=False).launch(
        server_name=args.host, server_port=args.port, share=args.share)
