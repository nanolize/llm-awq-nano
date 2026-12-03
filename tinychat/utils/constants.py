def init():
    globals().update(
        max_seq_len=8192, max_batch_size=1, llama_multiple_of=256,
        mem_efficient_load=False, LLAVA_IGNORE_INDEX=-100,
        LLAVA_DEFAULT_IMAGE_TOKEN="<image>", LLAVA_DEFAULT_IMAGE_TOKEN_IDX=-200,
        LLAVA_DEFAULT_IMAGE_PATCH_TOKEN="<im_patch>", LLAVA_DEFAULT_IMAGE_PATCH_TOKEN_IDX=32000,
        LLAVA_DEFAULT_IM_START_TOKEN="<im_start>", LLAVA_DEFAULT_IM_END_TOKEN="<im_end>",
        LLAVA_DEFAULT_IM_TOKEN_PLACE_HOLDER="<image>", AUTO_FILL_IM_TOKEN_HOLDER="<im_holder>",
        CONTROLLER_HEART_BEAT_EXPIRATION=30, WORKER_HEART_BEAT_INTERVAL=15,
    )


init()
