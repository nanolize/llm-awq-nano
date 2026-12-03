from .stream_gen import media_stream

context_tokens, context_time, total_tokens, generation_time_list = 0, 0., 0, []


def NVILAStreamGenerator(model, gen_params, input, media=None, media_cfg=None, start_pos=0, device="cuda:0",
                         stream_interval=2, echo=False, stop_token_ids=[], image_tensor=None,
                         chunk_prefilling=False, quant_llm=False):
    prompt = "<|im_start|>" + input if chunk_prefilling and start_pos else input
    yield from media_stream(model, gen_params, prompt, media, media_cfg, start_pos, device, stream_interval,
                            echo, stop_token_ids, chunk_prefilling, quant_llm, globals())
