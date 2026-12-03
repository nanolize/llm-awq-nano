from .stream_gen import media_stream

context_tokens, context_time, total_tokens, generation_time_list = 0, 0., 0, []


def InternVLStreamGenerator(model, gen_params, input, media=None, media_cfg=None, start_pos=0, device="cuda:0",
                            stream_interval=2, echo=False, stop_token_ids=[], image_tensor=None,
                            chunk_prefilling=False, quant_llm=False):
    prompt = "<|im_start|>" + input if chunk_prefilling and start_pos else input
    for kind in ("image", "video"):
        if media is not None and kind in media:
            model.img_context_token_id = model.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
            for frame in media[kind]:
                region = "<img>" + "<IMG_CONTEXT>" * (256 * frame.size(0)) + "</img>"
                prompt = prompt.replace("<image>", region, 1)
    yield from media_stream(model, gen_params, prompt, media, media_cfg, start_pos, device, stream_interval,
                            echo, stop_token_ids, chunk_prefilling, quant_llm, globals())
