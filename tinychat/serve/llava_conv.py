# Copyright 2023 Haotian Liu (LLaVA).
# SPDX-License-Identifier: Apache-2.0
if not __package__ and __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import base64
from dataclasses import dataclass, replace
from enum import Enum, auto
from io import BytesIO

from tinychat.utils.prompt_templates import HUMAN_SYSTEM, USER_SYSTEM, VISION_SYSTEM


class SeparatorStyle(Enum):
    SINGLE, TWO, MPT, PLAIN, LLAMA_2 = (auto(), auto(), auto(), auto(), auto())


@dataclass
class Conversation:
    system: str
    roles: tuple
    messages: list
    offset: int
    sep_style: SeparatorStyle = SeparatorStyle.SINGLE
    sep: str = "###"
    sep2: str = None
    version: str = "Unknown"
    skip_next: bool = False
    image_loaded: bool = False

    def get_prompt(self):
        turns = self.messages
        if turns and type(turns[0][1]) is tuple:
            role, image_message = turns[0]
            turns = [(role, image_message[0].strip()), *turns[1:]]
            if "mmtag" in self.version:
                turns[:0] = [(self.roles[0], "<Image><image></Image>"), (self.roles[1], "Received.")]
        style = self.sep_style
        if style not in tuple(SeparatorStyle):
            raise ValueError(f"Invalid style: {style}")
        llama = style == SeparatorStyle.LLAMA_2
        plain = style == SeparatorStyle.PLAIN
        pieces = [] if llama else [self.system if plain else self.system + self.sep]
        for i, (role, payload) in enumerate(turns):
            content = payload[0] if type(payload) is tuple else payload
            ending = self.sep2 if i % 2 and (plain or style == SeparatorStyle.TWO) else self.sep
            if llama:
                if i == 0:
                    assert payload, "first message should not be none"
                    assert role == self.roles[0], "first message should come from user"
                    content = f"<<SYS>>\n{self.system}\n<</SYS>>\n\n{content}"
                if payload:
                    pieces.append(" " + content + " " + self.sep2 if i % 2 else f"{self.sep}[INST] {content} [/INST]")
            elif style == SeparatorStyle.MPT:
                pieces.append(role + (content + ending if payload else ""))
            elif plain:
                if payload:
                    pieces.append(content + ending)
            else:
                if role:
                    pieces.append(role + ":")
                    if payload:
                        pieces.append(" ")
                if payload:
                    pieces.append(content)
                    if role or style == SeparatorStyle.TWO:
                        pieces.append(ending)
        prompt = "".join(pieces)
        return prompt.lstrip(self.sep) if llama else prompt

    def append_message(self, role, message):
        self.messages.extend(([role, message],))

    def get_images(self, return_pil=False):
        processed = []
        for _, payload in self.messages[self.offset::2]:
            if type(payload) is tuple:
                img = _prepare_image(payload[1], payload[2])
                if not return_pil:
                    with BytesIO() as buf:
                        img.save(buf, "PNG")
                        img = base64.b64encode(buf.getvalue()).decode("ascii")
                processed.append(img)
        return processed

    def to_gradio_chatbot(self):
        turns = self.messages[self.offset:]
        rows = []
        for i in range(0, len(turns), 2):
            question = turns[i][1]
            if type(question) is not tuple:
                answer = turns[i + 1][1] if i + 1 < len(turns) else None
                rows.append([question, answer])
        return rows

    def copy(self):
        return replace(self, messages=list(map(list, self.messages)), skip_next=False)

    def dict(self):
        result = {name: getattr(self, name) for name in ("system", "roles", "messages", "offset", "sep", "sep2")}
        if self.get_images():
            result["messages"] = [[role, item[0] if type(item) is tuple else item] for role, item in self.messages]
        return result


def _prepare_image(image, mode):
    from PIL import Image

    width, height = image.size
    if mode == "Pad" and width != height:
        side = max(width, height)
        padded = Image.new(image.mode, (side, side), (122, 116, 104))
        padded.paste(image, ((side - width) // 2, (side - height) // 2))
        image = padded
    elif mode == "Resize":
        image = image.resize((336, 336))
    elif mode not in ("Pad", "Default", "Crop"):
        raise ValueError(f"Invalid image_process_mode: {mode}")
    short, long = sorted(image.size)
    ratio = long / short
    small = int(min(short, 400, 800 / ratio))
    big = int(small * ratio)
    if big != long:
        return image.resize((small, big) if height > width else (big, small))
    return image


_seed = (("Human", "What are the key differences between renewable and non-renewable energy sources?"),
         ("Assistant", """Renewable energy sources are those that can be replenished naturally in a relatively short amount of time, such as solar, wind, hydro, geothermal, and biomass. Non-renewable energy sources, on the other hand, are finite and will eventually be depleted, such as coal, oil, and natural gas. Here are some key differences between renewable and non-renewable energy sources:
1. Availability: Renewable energy sources are virtually inexhaustible, while non-renewable energy sources are finite and will eventually run out.
2. Environmental impact: Renewable energy sources have a much lower environmental impact than non-renewable sources, which can lead to air and water pollution, greenhouse gas emissions, and other negative effects.
3. Cost: Renewable energy sources can be more expensive to initially set up, but they typically have lower operational costs than non-renewable sources.
4. Reliability: Renewable energy sources are often more reliable and can be used in more remote locations than non-renewable sources.
5. Flexibility: Renewable energy sources are often more flexible and can be adapted to different situations and needs, while non-renewable sources are more rigid and inflexible.
6. Sustainability: Renewable energy sources are more sustainable over the long term, while non-renewable sources are not, and their depletion can lead to economic and social instability.
"""))
_visual = ("A chat between a curious user and an artificial intelligence assistant. "
           "The assistant is able to understand the visual content that the user provides, and assist the user with a variety of tasks using natural language."
           "The visual content will be provided with the following format: <Image>visual content</Image>.")
_safe = """You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.

If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information."""
conv_llava_v0 = Conversation(HUMAN_SYSTEM, ("Human", "Assistant"), (), 0)
conv_vicuna_v0 = replace(conv_llava_v0, messages=_seed, offset=2)
conv_vicuna_v1 = Conversation(USER_SYSTEM, ("USER", "ASSISTANT"), (), 0, SeparatorStyle.TWO, " ", "</s>", "default")
empty_conv = replace(conv_vicuna_v1, system="", roles=("", ""), sep="", version="no-sys")
conv_llama_2 = replace(conv_vicuna_v1, system=_safe, sep_style=SeparatorStyle.LLAMA_2, sep="<s>", version="llama_v2")
conv_llava_llama_2 = replace(conv_llama_2, system=VISION_SYSTEM)
conv_llava_plain = Conversation("", ("", ""), (), 0, SeparatorStyle.PLAIN, "\n")
conv_llava_v0_mmtag = replace(conv_llava_v0, system=_visual, version="v0_mmtag")
conv_llava_v1 = replace(conv_vicuna_v1, system=HUMAN_SYSTEM, version="v1")
conv_llava_v1_mmtag = replace(conv_llava_v1, system=_visual, version="v1_mmtag")
conv_mpt = Conversation("<|im_start|>system\nA conversation between a user and an LLM-based AI assistant. The assistant gives helpful and honest answers.",
                        ("<|im_start|>user\n", "<|im_start|>assistant\n"), (), 0,
                        SeparatorStyle.MPT, "<|im_end|>", version="mpt")
default_conversation = conv_vicuna_v1
conv_templates = dict(default=conv_vicuna_v1, v1=conv_vicuna_v1, vicuna_v1=conv_vicuna_v1, v0=conv_vicuna_v0,
                      llama_2=conv_llama_2, plain=conv_llava_plain, v0_plain=conv_llava_plain,
                      llava_v0=conv_llava_v0, llava_v1=conv_llava_v1, llava_llama_2=conv_llava_llama_2,
                      v0_mmtag=conv_llava_v0_mmtag, v1_mmtag=conv_llava_v1_mmtag, mpt=conv_mpt)
conv_templates["no-sys"] = empty_conv


def get_conversation(version: str):
    return conv_templates.get(version, default_conversation).copy()


if __name__ == "__main__":
    print(default_conversation.get_prompt())
