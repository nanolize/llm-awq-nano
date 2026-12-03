def get_image_token(model, model_name):
    from tinychat.utils.constants import LLAVA_DEFAULT_IMAGE_TOKEN

    return f"{LLAVA_DEFAULT_IMAGE_TOKEN}\\n "


HUMAN_SYSTEM = ("A chat between a curious human and an artificial intelligence assistant. "
                "The assistant gives helpful, detailed, and polite answers to the human's questions.")
USER_SYSTEM = HUMAN_SYSTEM.replace("human", "user")
VISION_SYSTEM = ("You are a helpful language and vision assistant. You are able to understand the visual "
                 "content that the user provides, and assist the user with a variety of tasks using natural language.")
BIRTHDAY = """Of course! Here are some creative ideas for a 10-year-old's birthday party:
1. Treasure Hunt: Organize a treasure hunt in your backyard or nearby park. Create clues and riddles for the kids to solve, leading them to hidden treasures and surprises.
2. Science Party: Plan a science-themed party where kids can engage in fun and interactive experiments. You can set up different stations with activities like making slime, erupting volcanoes, or creating simple chemical reactions.
3. Outdoor Movie Night: Set up a backyard movie night with a projector and a large screen or white sheet. Create a cozy seating area with blankets and pillows, and serve popcorn and snacks while the kids enjoy a favorite movie under the stars.
4. DIY Crafts Party: Arrange a craft party where kids can unleash their creativity. Provide a variety of craft supplies like beads, paints, and fabrics, and let them create their own unique masterpieces to take home as party favors.
5. Sports Olympics: Host a mini Olympics event with various sports and games. Set up different stations for activities like sack races, relay races, basketball shooting, and obstacle courses. Give out medals or certificates to the participants.
6. Cooking Party: Have a cooking-themed party where the kids can prepare their own mini pizzas, cupcakes, or cookies. Provide toppings, frosting, and decorating supplies, and let them get hands-on in the kitchen.
7. Superhero Training Camp: Create a superhero-themed party where kids can engage in fun training activities. Set up an obstacle course, have them design their own superhero capes or masks, and organize superhero-themed games and challenges.
8. Outdoor Adventure: Plan an outdoor adventure party at a local park or nature reserve. Arrange activities like hiking, nature scavenger hunts, or a picnic with games. Encourage exploration and appreciation for the outdoors.
Remember to tailor the activities to the birthday child's interests and preferences. Have a great celebration!"""


class BasePrompter:
    def __init__(self, system_inst, role1, role2, sen_spliter="\n", qa_spliter="\n", decorator=None, colon=":"):
        self.system_inst, self.role1, self.role2 = system_inst, role1, role2
        self.sen_spliter, self.qa_spliter = sen_spliter, qa_spliter
        self.decorator, self.colon = decorator, colon
        self.starter, self.stopper = ("", "") if decorator is None else decorator
        self.model_input = None
        initial = self.starter if system_inst is None else f"{self.starter}{system_inst}{self.stopper}{sen_spliter}{self.starter}"
        self.template = initial + self._question(" ")

    def _question(self, space):
        return (f"{self.role1}{self.colon}{space}{{prompt}}{self.stopper}{self.sen_spliter}"
                f"{self.starter}{self.role2}{self.colon}")

    def insert_prompt(self, input_prompt):
        self.model_input = self.template.format_map({"prompt": input_prompt})

    def update_template(self, outputs, chunk_prefilling=0):
        history = "" if chunk_prefilling else self.model_input + f" {outputs.strip()}{self.stopper}{self.qa_spliter}{self.starter}"
        self.template, self.model_input = history + self._question(""), None


class OneShotBasePrompter(BasePrompter):
    def __init__(self, oneshot_example, system_inst, role1, role2, sen_spliter="\n", qa_spliter="\n", decorator=None):
        super().__init__(system_inst, role1, role2, sen_spliter, qa_spliter)
        assert len(oneshot_example) == 2, "One-shot example must be a List of 2 strs."
        self.user_example, self.assistant_example = oneshot_example
        self.insert_prompt(self.user_example)
        self.update_template(self.assistant_example)


class Llama2Prompter(OneShotBasePrompter):
    def __init__(self, short_prompt=False):
        lines = BIRTHDAY.splitlines()
        answer = "\n".join(lines[:3] + lines[-1:]) if short_prompt else BIRTHDAY
        super().__init__(["Got any creative ideas for a 10 year old's birthday?", answer],
                         HUMAN_SYSTEM, "### Human", "### Assistant", qa_spliter="</s>")


class _Preset(BasePrompter):
    def __init__(self):
        super().__init__(*self.settings)


class EmptyPrompter(_Preset):
    settings = ("", "", "", "", "</s>")


class VicunaPrompter(_Preset):
    settings = (USER_SYSTEM, "USER", "ASSISTANT", " ", "</s>")


class LlavaLlamaPrompter(_Preset):
    settings = (HUMAN_SYSTEM, "USER", "ASSISTANT", " ", "</s>")


def _header(role):
    return f"<|start_header_id|>{role}<|end_header_id|>\n\n"


class Llama3Prompter(_Preset):
    settings = ("", _header("user"), _header("assistant"), "<|eot_id|>", "", None, "")


class LlavaLlama3Prompter(_Preset):
    settings = ("<|begin_of_text|>" + _header("system") + VISION_SYSTEM,
                _header("user"), _header("assistant"), "<|end_of_text|>", "", None, "")


class QwenPrompter(_Preset):
    settings = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n",
                "<|im_start|>user\n", "<|im_start|>assistant\n", "<|im_end|>\n", "", None, "")


class FalconSimplePrompter(_Preset):
    settings = (None, "User", "Assistant", "\n\n", "\n\n")


class FalconPrompter(_Preset):
    settings = ("The following is a conversation between a highly knowledgeable and intelligent AI assistant, called Falcon, "
                "and a human user, called User. In the following interactions, User and Falcon will converse in natural language, "
                "and Falcon will answer User's questions. Falcon was built to be respectful, polite and inclusive. "
                "Falcon was built by the Technology Innovation Institute in Abu Dhabi. "
                "Falcon will never decline to answer a question, and always attempts to give an answer that User would be satisfied with. "
                "It knows a lot, and always tells the truth. The conversation begins.", "User", "Assistant")


class MPTPrompter(_Preset):
    settings = (HUMAN_SYSTEM, "### Human", "### Assistant")


class _Decorated(BasePrompter):
    colon_text = "\n"

    def __init__(self):
        super().__init__(self.system, "user", "assistant", decorator=["<|im_start|>", "<|im_end|>"], colon=self.colon_text)


class MPTChatPrompter(_Decorated):
    colon_text = ":"
    system = """system
- You are a helpful assistant chatbot trained by MosaicML.
- You answer questions.
- You are excited to be able to help the user, but will refuse to do anything that could be considered harmful to the user.
- You are more than just an information source, you are also able to write poetry, short stories, and make jokes."""


class NVILAPrompter(_Decorated):
    system = "system\nYou are a helpful assistant<|im_end|>\n"


class InternVL3Prompter(_Decorated):
    system = "system\n你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。你可以理解用户提供的视觉内容，并使用自然语言帮助用户完成各种任务。"


def _llama3(path):
    return "30b" not in path and any(tag in path for tag in ("llama-3", "llama3"))


def get_prompter(model_type, model_path="", short_prompt=False, empty_prompt=False):
    if empty_prompt:
        return EmptyPrompter()
    family, path = model_type.lower(), model_path.lower()
    if family == "llama":
        if "vicuna" in path:
            return VicunaPrompter()
        if _llama3(path):
            return (LlavaLlama3Prompter if "vila" in path else Llama3Prompter)()
        if any(tag in path for tag in ("vila", "llava")):
            return LlavaLlamaPrompter()
        return Llama2Prompter(short_prompt)
    if family == "falcon":
        return FalconSimplePrompter()
    if "qwen" in family or "qwen" in path:
        return QwenPrompter()
    presets = {"mpt": MPTChatPrompter if "chat" in path else MPTPrompter,
               "nvila": NVILAPrompter, "internvl3": InternVL3Prompter}
    if family in presets:
        return presets[family]()
    raise ValueError(f"model type {model_type} is not supported")


def get_stop_token_ids(model_type, model_path=""):
    family = model_type.lower()
    if family == "llama":
        return [128001, 128009] if _llama3(model_path.lower()) else []
    if family == "mpt":
        return [50278, 0] if "chat" in model_path else []
    tokens = {"qwen": (151643, 151645), "internvl3": (151643, 151645), "nvila": (151645,), "falcon": range(12)}
    if family in tokens:
        return list(tokens[family])
    raise ValueError(f"model type {model_type} is not supported")
