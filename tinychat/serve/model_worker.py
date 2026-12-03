# Copyright 2023 Haotian Liu (LLaVA).
# SPDX-License-Identifier: Apache-2.0
if not __package__ and __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import asyncio
import copy
import json
import threading
import time

from tinychat.serve.worker_options import MULTIMODAL_HINT, logger, worker_id, worker_options

if __name__ == "__main__":
    options = worker_options()

import requests
import uvicorn
from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.responses import StreamingResponse

from tinychat.chat_runtime import load_vila, prepare_images
from tinychat.utils.log_utils import pretty_print_semaphore, server_error_msg
from tinychat.utils.prompt_templates import get_image_token, get_stop_token_ids

def _frame(text, code=0):
    return json.dumps(dict(text=text, error_code=code)).encode("utf-8") + b"\x00"


class ModelWorker:
    split_llm = False

    def __init__(self, controller_addr, worker_addr, worker_id, no_register, model_type, model_path,
                 model_name, quant_path, precision, device):
        self.controller_addr, self.worker_addr, self.worker_id = controller_addr, worker_addr, worker_id
        self.model_type, self.model_path, self.device = model_type, model_path, device
        pieces = model_path.rstrip("/").split("/")
        if model_name is None:
            model_name = "_".join(pieces[-2:]) if pieces[-1].startswith("checkpoint-") else pieces[-1]
        self.model_name = model_name + ("-4bit-AWQ" if precision == "W4A16" else "")
        self.is_multimodal = any(tag in self.model_name.lower() for tag in ("llava", "vila"))
        self.limit, self.counter, self.semaphore = 5, 0, None
        logger.info(f"Loading the model {self.model_name} on worker {worker_id} ...")
        self.model, self.tokenizer, tower = load_vila(model_path.rstrip("/"), quant_path, precision, device,
                                                      self.split_llm, serving=True)
        self.image_processor = tower.image_processor
        if not no_register:
            self.register_to_controller()
            self.heart_beat_thread = threading.Thread(target=self._periodic_heartbeat, daemon=True)
            self.heart_beat_thread.start()

    def _periodic_heartbeat(self):
        from tinychat.utils.constants import WORKER_HEART_BEAT_INTERVAL
        while True:
            time.sleep(WORKER_HEART_BEAT_INTERVAL)
            self.send_heart_beat()

    def register_to_controller(self):
        logger.info("Register to controller")
        payload = dict(worker_name=self.worker_addr, check_heart_beat=True, worker_status=self.get_status())
        response = requests.post(f"{self.controller_addr}/register_worker", json=payload)
        assert response.status_code == 200

    def send_heart_beat(self):
        logger.info(f"Send heart beat. Models: {[self.model_name]}. Semaphore: {pretty_print_semaphore(self.semaphore)}. global_counter: {self.counter}")
        while True:
            try:
                payload = dict(worker_name=self.worker_addr, queue_length=self.get_queue_length())
                reply = requests.post(f"{self.controller_addr}/receive_heart_beat", json=payload, timeout=5)
                exists = reply.json()["exist"]
                break
            except requests.exceptions.RequestException as error:
                logger.error(f"heart beat error: {error}")
                time.sleep(5)
        if not exists:
            self.register_to_controller()

    def get_queue_length(self):
        sem = self.semaphore
        return 0 if sem is None else self.limit - sem._value + len(sem._waiters or ())

    def get_status(self):
        return dict(model_names=[self.model_name], speed=1, queue_length=self.get_queue_length())

    def generate_stream(self, params):
        from tinychat.utils import constants
        from tinychat.utils.llava_image_processing import load_image_from_base64
        from tinychat.utils.conversation_utils import gen_params
        from tinychat.stream_generators.llava_stream_gen import LlavaStreamGenerator

        prompt = original = params["prompt"]
        media = params.get("images")
        pixels = None
        marker = constants.LLAVA_DEFAULT_IMAGE_TOKEN
        if self.is_multimodal and media:
            if prompt.count(marker) != len(media):
                raise ValueError("Number of images does not match number of <image> tokens in prompt")
            pixels = prepare_images([load_image_from_base64(item) for item in media], self.image_processor,
                                    self.model.config, self.model.device)
            if getattr(self.model.config, "mm_use_im_start_end", False):
                prompt = prompt.replace(marker, constants.LLAVA_DEFAULT_IM_START_TOKEN + marker + constants.LLAVA_DEFAULT_IM_END_TOKEN)
        sampling = copy.copy(gen_params)
        sampling.temp, sampling.top_p = (float(params.get(key, 1.0)) for key in ("temperature", "top_p"))
        sampling.n_predict = min(1024, int(params.get("max_new_tokens", 256)))
        stops = get_stop_token_ids(self.model_type, self.model_path)
        prompt = prompt.replace(constants.LLAVA_DEFAULT_IM_TOKEN_PLACE_HOLDER, get_image_token(self.model, self.model_path))
        stream = LlavaStreamGenerator(self.model, self.tokenizer, prompt, 0, sampling, device=self.model.device,
                                      stop_token_ids=stops, image_tensor=pixels)
        count = 0
        generated = original
        for event in stream:
            words = event["text"].strip().split(" ")
            boundary = len(words) - 1
            if boundary > count:
                generated += " ".join(words[count:boundary]) + " "
                count = boundary
                yield _frame(generated)
        yield _frame(generated + " ".join(words[count:]))

    def generate_stream_gate(self, params):
        import torch
        try:
            yield from self.generate_stream(params)
        except Exception as error:
            if isinstance(error, ValueError):
                print("Caught ValueError:", error)
            elif isinstance(error, torch.cuda.CudaError):
                print("Caught torch.cuda.CudaError:", error)
            else:
                print("Caught Unknown Error", error)
            yield _frame(server_error_msg, 1)


def worker_app():
    api = FastAPI()

    @api.post("/worker_generate_stream")
    async def generate_stream(request: Request):
        worker = api.state.worker
        worker.counter += 1
        payload = await request.json()
        if worker.semaphore is None:
            worker.semaphore = asyncio.Semaphore(worker.limit)
        await worker.semaphore.acquire()
        try:
            worker.send_heart_beat()
            stream = worker.generate_stream_gate(payload)
            tasks = BackgroundTasks()
            async def release_slot():
                worker.semaphore.release()

            tasks.add_task(release_slot)
            tasks.add_task(worker.send_heart_beat)
            return StreamingResponse(stream, background=tasks)
        except BaseException:
            worker.semaphore.release()
            raise

    @api.post("/worker_get_status")
    async def get_status():
        return api.state.worker.get_status()

    return api


app = worker_app()


def run(app, worker_class, args):
    logger.info(f"args: {args}")
    if args.multi_modal:
        logger.warning(MULTIMODAL_HINT)
    service = worker_class(args.controller_address, args.worker_address, worker_id, args.no_register, args.model_type,
                           args.model_path, args.model_name, args.quant_path, args.precision, args.device)
    service.limit = args.limit_model_concurrency
    app.state.worker = service
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    run(app, ModelWorker, options)
