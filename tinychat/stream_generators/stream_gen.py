import gc
import time
import torch
from transformers.generation.logits_process import (
    LogitsProcessorList, RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper,
)

context_tokens, context_time, total_tokens, generation_time_list = 0, 0., 0, []


def prepare_logits_processor(temperature, repetition_penalty, top_p, top_k, min_tokens_to_keep=1):
    filters = LogitsProcessorList()
    if temperature != 1 and temperature >= 1e-5:
        filters.append(TemperatureLogitsWarper(temperature))
    if repetition_penalty > 1:
        filters.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))
    if 1e-8 <= top_p < 1:
        filters.append(TopPLogitsWarper(top_p))
    if top_k > 0:
        filters.append(TopKLogitsWarper(top_k, min_tokens_to_keep=min_tokens_to_keep))
    return filters


@torch.inference_mode()
def stream(ids, tokenizer, params, device, interval, echo, stop, step, stats, *, media=False, llava=False):
    history = list(ids)
    prompt_len = len(history)
    filters = prepare_logits_processor(params.temp, 1. if media or llava else params.repeat_penalty, params.top_p,
                                       params.top_k if params.top_k > 0 else params.n_vocab)
    stop.append(tokenizer.eos_token_id)
    for index in range(params.n_predict):
        torch.cuda.synchronize()
        start = time.time()
        if index:
            inputs = torch.tensor([[token]], device=device)
        else:
            inputs = ids if llava else torch.as_tensor([ids], device=device)
        logits, consumed = step(inputs, index)
        torch.cuda.synchronize()
        duration = time.time() - start
        if media:
            infinite = logits.isinf().sum().item()
            if infinite:
                print(f"{infinite} of {logits.numel()}")
                print("{},{}".format(logits.max(), logits.min()))
        scores = logits[:, -1]
        if filters:
            previous = None
            if params.repeat_penalty > 1:
                previous = ids if llava else torch.as_tensor([history], device=logits.device)
            scores = filters(previous, scores)[0]
        elif not (media or llava):
            scores = scores[0]
        if params.temp < 1e-5 or params.top_p < 1e-8:
            token = int(scores.argmax())
            if llava:
                print(token)
        else:
            prob = (scores.float() if media else scores).softmax(-1)
            if media and not prob.isfinite().all():
                print("[Error] Invalid probabilities detected (Inf/Nan exists). Saving the tensor and exiting...")
                torch.save(scores, "last_token_logits.pt")
                raise SystemExit
            token = int(prob.multinomial(1))
        history.append(token)
        if index == 0:
            stats.update(context_tokens=consumed, context_time=duration, generation_time_list=[])
        else:
            stats["generation_time_list"].append(duration)
        done = token in stop
        if done or index % interval == 0 or index + 1 == params.n_predict:
            decoded = tokenizer.decode(history if echo else history[prompt_len:], skip_special_tokens=True,
                                       spaces_between_special_tokens=False)
            usage = dict(prompt_tokens=prompt_len, completion_tokens=index, total_tokens=prompt_len+index)
            yield dict(text=decoded, usage=usage.copy(), finish_reason=None, timing=None)
        if done:
            break
    reason = "length" if index + 1 == params.n_predict else "stop"
    stats["total_tokens"] = stats["context_tokens"] + len(stats["generation_time_list"])
    timing = {key: stats[key] for key in ("context_time", "context_tokens", "total_tokens", "generation_time_list")}
    yield dict(text=decoded, usage=usage, finish_reason=reason, timing=timing)
    del step, logits
    gc.collect()
    torch.cuda.empty_cache()


def StreamGenerator(model, tokenizer, input, start_pos, gen_params, device="cuda:0", stream_interval=2,
                    echo=False, stop_token_ids=[], chunk_prefilling=False, quant_llm=False):
    encoded = tokenizer(input)
    ids = encoded.input_ids[1:] if start_pos and chunk_prefilling else encoded["input_ids"]
    family = type(model).__name__.lower()
    native = any(name in family for name in ("llama", "falcon", "mpt", "qwen", "internvl"))
    cache = None
    def step(tokens, index):
        nonlocal start_pos, cache
        if native:
            opts = dict(start_pos=start_pos, chunk_prefilling=chunk_prefilling)
            if not quant_llm and any(s in family for s in ("llama", "qwen", "internvl")):
                opts["quant"] = False
            logits = model(tokens, **opts)
            start_pos += tokens.size(1)
        else:
            out = model(input_ids=tokens, use_cache=True, past_key_values=cache) if index else model(tokens)
            logits, cache = out.logits, out.past_key_values
        return logits, tokens.size(1)
    yield from stream(ids, tokenizer, gen_params, device, stream_interval, echo, stop_token_ids, step, globals())


def media_stream(model, params, prompt, media, media_cfg, position, device, interval, echo, stop,
                chunked, quant, stats):
    ids = model.tokenizer(prompt)["input_ids"]
    def step(tokens, index):
        nonlocal position
        logits, used = model.stream_gen(input_ids=tokens, media=None if index else media,
                                        media_cfg=None if index else media_cfg, start_pos=position,
                                        chunk_prefilling=chunked, quant_llm=quant)
        position += used
        return logits, used
    yield from stream(ids, model.tokenizer, params, device, interval, echo, stop, step, stats, media=True)
