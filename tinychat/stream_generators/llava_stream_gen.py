import torch
from tinychat.utils import constants
from .stream_gen import stream, prepare_logits_processor as processors

context_tokens, context_time, total_tokens, generation_time_list = 0, 0., 0, []


def prepare_logits_processor(temperature, repetition_penalty, top_p, top_k, min_tokens_to_keep=1):
    return processors(temperature, 1., top_p, top_k, min_tokens_to_keep)


def tokenizer_image_token(prompt, tokenizer, image_token_index=constants.LLAVA_DEFAULT_IMAGE_TOKEN_IDX,
                          return_tensors=None):
    segments = [tokenizer(part).input_ids for part in prompt.split("<image>")]
    skip = int(bool(segments[0]) and segments[0][0] == tokenizer.bos_token_id)
    ids = list(segments[0])
    for part in segments[1:]:
        ids.append(image_token_index)
        ids.extend(part[skip:])
    if return_tensors == "pt":
        return torch.as_tensor(ids, dtype=torch.long)
    if return_tensors is None:
        return ids
    raise ValueError(f"Unsupported tensor type: {return_tensors}")


def LlavaStreamGenerator(model, tokenizer, input, start_pos, gen_params, device="cuda:0", stream_interval=1,
                         echo=False, stop_token_ids=[], image_tensor=None, chunk_prefilling=False):
    continuation = bool(start_pos and chunk_prefilling)
    ids = tokenizer_image_token(("</s>" if continuation else "") + input, tokenizer, return_tensors="pt")[None].to(device)
    if continuation:
        ids = ids[:, 2:]
    position = torch.arange(start_pos, start_pos + ids.numel(), device=device)[None]
    native = any(n in type(model).__name__.lower() for n in ("llama", "llava", "mpt", "falcon"))
    cache = None
    def step(tokens, index):
        nonlocal start_pos, position, cache
        if index:
            position = position[:, -1:] + 1
        opts = dict(input_ids=tokens, images=image_tensor, position_ids=position,
                    attention_mask=torch.ones_like(tokens, dtype=torch.int))
        used = tokens.size(1) + 195 * (tokens[0] == constants.LLAVA_DEFAULT_IMAGE_TOKEN_IDX).sum().item()
        if native:
            logits = model(**opts, start_pos=start_pos, special_token="<image>" in input,
                           chunk_prefilling=chunk_prefilling)
            start_pos += used
        else:
            if index:
                opts["past_key_values"] = cache
            out = model(**opts, use_cache=True, output_attentions=False, output_hidden_states=False, return_dict=True)
            logits, cache = out.logits, out.past_key_values
        return logits, used
    yield from stream(ids, tokenizer, gen_params, device, stream_interval, echo, stop_token_ids, step, globals(), llava=True)
