from dataclasses import dataclass, replace
from enum import IntEnum

SeparatorStyle = IntEnum("SeparatorStyle", """
    ADD_COLON_SINGLE ADD_COLON_TWO ADD_COLON_SPACE_SINGLE NO_COLON_SINGLE NO_COLON_TWO
    ADD_NEW_LINE_SINGLE LLAMA2 CHATGLM CHATML CHATINTERN DOLLY RWKV PHOENIX ROBIN
    FALCON_CHAT CHATGLM3 INTERNVL_ZH MPT
""")


@dataclass
class Conversation:
    name: str
    system_template: str = "{system_message}"
    system_message: str = ""
    roles: tuple = ("USER", "ASSISTANT")
    messages: list = ()
    offset: int = 0
    sep_style: SeparatorStyle = SeparatorStyle.ADD_COLON_SINGLE
    sep: str = "\n"
    sep2: str = None
    stop_str: object = None
    stop_token_ids: list = None

    def get_prompt(self):
        s = self.sep_style
        styles = SeparatorStyle
        system = self.system_template.format(system_message=self.system_message)
        if s in (styles.ADD_COLON_SINGLE, styles.ADD_COLON_TWO, styles.ADD_COLON_SPACE_SINGLE,
                 styles.ROBIN, styles.MPT):
            system += self.sep
        elif s in (styles.ADD_NEW_LINE_SINGLE, styles.CHATGLM, styles.CHATML) and system:
            system += self.sep + ("\n" if s == styles.CHATML else "")
        elif s == styles.FALCON_CHAT:
            system = system + self.sep if self.system_message else ""
        elif s == styles.CHATGLM3 and not self.system_message:
            system = ""
        elif s == styles.INTERNVL_ZH:
            system = self.system_message + self.sep
        elif s == styles.LLAMA2 and not self.system_message:
            system = "[INST] "
        if s not in tuple(styles):
            raise ValueError(f"Invalid style: {s}")
        parts = [system]
        for i, (role, msg) in enumerate(self.messages):
            sep = self.sep
            if i % 2 and s in (styles.ADD_COLON_TWO, styles.NO_COLON_TWO, styles.LLAMA2,
                               styles.CHATINTERN, styles.DOLLY, styles.INTERNVL_ZH):
                sep = self.sep2
            tag = role + ":"
            between = " "
            if s == styles.LLAMA2:
                tag = self.roles[i % 2]
                if i == 0 and msg:
                    parts.append(msg + " ")
                    continue
            elif s in (styles.NO_COLON_SINGLE, styles.NO_COLON_TWO, styles.MPT):
                tag, between = role, ""
                if s == styles.MPT and type(msg) is tuple:
                    msg = msg[0]
            elif s in (styles.CHATML, styles.ADD_NEW_LINE_SINGLE):
                tag, between = role + "\n", ""
                if s == styles.CHATML:
                    sep += "\n"
            elif s == styles.CHATGLM:
                if i % 2 == 0:
                    parts.append(f"[Round {i // 2 + int(self.name == 'chatglm2')}]{self.sep}")
                tag, between = role + "：", ""
            elif s == styles.CHATGLM3:
                tag, between, sep = role, "\n ", ""
            elif s == styles.CHATINTERN:
                between = ""
                if msg:
                    sep += "\n"
            elif s in (styles.ROBIN, styles.DOLLY):
                tag, between = role + ":\n", ""
                if s == styles.DOLLY and i % 2 and msg:
                    sep += "\n\n"
            elif s == styles.PHOENIX:
                tag, between, sep = role + ": <s>", "", "</s>"
            elif s == styles.ADD_COLON_SPACE_SINGLE:
                tag, between = role + ": ", ""
            elif s == styles.RWKV and msg:
                msg = msg.replace("\r\n", "\n").replace("\n\n", "\n")
                sep = "\n\n"
            parts.append(tag)
            if msg:
                parts.extend((between, msg, sep))
        return "".join(parts)

    def set_system_message(self, system_message):
        self.system_message = system_message

    def append_message(self, role, message):
        self.messages.append([role, message])

    def update_last_message(self, message):
        self.messages[-1][-1] = message

    def to_gradio_chatbot(self):
        tail = [v for _, v in self.messages[self.offset:]]
        return [[tail[i], tail[i+1] if i+1 < len(tail) else None] for i in range(0, len(tail), 2)]

    def to_openai_api_messages(self):
        rows = [dict(role="system", content=self.system_message)]
        for i, (_, msg) in enumerate(self.messages[self.offset:]):
            if i % 2 == 0 or msg is not None:
                rows.append(dict(role=("user", "assistant")[i % 2], content=msg))
        return rows

    def copy(self):
        return replace(self, messages=[list(row) for row in self.messages])

    def dict(self):
        return dict(template_name=self.name, system_message=self.system_message,
                    roles=self.roles, messages=self.messages, offset=self.offset)


conv_templates = {}


def register_conv_template(template, override=False):
    assert override or template.name not in conv_templates, f"{template.name} has been registered."
    conv_templates[template.name] = template


def get_conv_template(name: str) -> Conversation:
    template = conv_templates[name]
    return template.copy()


for name in ("Hermes-2", "internlm2-chat", "phi3-chat", "internvl2_5"):
    phi = name == "phi3-chat"
    def tag(role):
        return (f"<|{role}|>" if phi else f"<|im_start|>{role}") + "\n"

    register_conv_template(Conversation(
        name, tag("system") + "{system_message}",
        "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。"
        if name == "internvl2_5" else "你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，英文名叫InternVL, 是一个有用无害的人工智能助手。",
        (tag("user"), tag("assistant")), sep_style=SeparatorStyle.MPT,
        sep="<|end|>" if phi else "<|im_end|>" + ("\n" if name == "internvl2_5" else ""),
        stop_str="<|endoftext|>" if name == "Hermes-2" else None,
    ))
