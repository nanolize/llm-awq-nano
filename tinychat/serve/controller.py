# Copyright 2023 Haotian Liu (LLaVA).
# SPDX-License-Identifier: Apache-2.0
if not __package__ and __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import threading
import time
from dataclasses import dataclass
from enum import Enum, auto

from tinychat.utils.log_utils import build_logger, server_error_msg

logger = build_logger("controller", "controller.log")

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--host", default="localhost")
    cli.add_argument("--port", default=21001, type=int)
    cli.add_argument("--dispatch-method", choices=("lottery", "shortest_queue"), default="shortest_queue")
    options = cli.parse_args()

import numpy as np
import requests
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from tinychat.utils.constants import CONTROLLER_HEART_BEAT_EXPIRATION

app = FastAPI()


class DispatchMethod(Enum):
    LOTTERY, SHORTEST_QUEUE = auto(), auto()

    @classmethod
    def from_str(cls, name):
        if name in ("shortest_queue", "lottery"):
            return cls[name.upper()]
        raise ValueError("Invalid dispatch method")


@dataclass
class WorkerInfo:
    model_names: list
    speed: int
    queue_length: int
    check_heart_beat: bool
    last_heart_beat: float


def heart_beat_controller(controller):
    while True:
        time.sleep(CONTROLLER_HEART_BEAT_EXPIRATION)
        controller.remove_stable_workers_by_expiration()


class Controller:
    def __init__(self, dispatch_method: str):
        self.dispatch_method, self.worker_info = DispatchMethod.from_str(dispatch_method), {}
        self.heart_beat_thread = threading.Thread(target=heart_beat_controller, args=(self,), daemon=True)
        self.heart_beat_thread.start()
        logger.info("Init controller")

    def get_worker_status(self, worker_name):
        try:
            reply = requests.post(f"{worker_name}/worker_get_status", timeout=5)
        except requests.exceptions.RequestException as error:
            logger.error(f"Get status fails: {worker_name}, {error}")
            return None
        if reply.status_code == 200:
            return reply.json()
        logger.error(f"Get status fails: {worker_name}, {reply}")
        return None

    def register_worker(self, worker_name, check_heart_beat, worker_status):
        kind = "an existing" if worker_name in self.worker_info else "a new"
        logger.info(f"Register {kind} worker: {worker_name}")
        status = worker_status or self.get_worker_status(worker_name)
        if not status:
            return False
        record = WorkerInfo(status["model_names"], status["speed"], status["queue_length"], check_heart_beat, time.time())
        self.worker_info[worker_name] = record
        logger.info(f"Register done: {worker_name}, {status}")
        return True

    def remove_worker(self, worker_name):
        self.worker_info.pop(worker_name)

    def refresh_all_workers(self):
        previous, self.worker_info = self.worker_info, {}
        for addr, info in previous.items():
            if not self.register_worker(addr, info.check_heart_beat, None):
                logger.info(f"Remove stale worker: {addr}")

    def list_models(self):
        return list({name for info in self.worker_info.copy().values() for name in info.model_names})

    def get_worker_address(self, model_name):
        candidates = {url: info for url, info in self.worker_info.copy().items() if model_name in info.model_names}
        urls = list(candidates)
        if self.dispatch_method == DispatchMethod.LOTTERY:
            weights = np.array([w.speed for w in candidates.values()], dtype="float32")
            total = weights.sum()
            return "" if total < 1e-4 else urls[np.random.choice(len(urls), p=weights / total)]
        if self.dispatch_method != DispatchMethod.SHORTEST_QUEUE:
            raise ValueError(f"Invalid dispatch method: {self.dispatch_method}")
        if not urls:
            return ""
        delays = [w.queue_length / w.speed for w in candidates.values()]
        selected = urls[int(np.argmin(delays))]
        candidates[selected].queue_length += 1
        logger.info(f"names: {urls}, queue_lens: {delays}, ret: {selected}")
        return selected

    def receive_heart_beat(self, worker_name, queue_length):
        info = self.worker_info.get(worker_name)
        if info is None:
            logger.info(f"Receive unknown heart beat. {worker_name}")
            return False
        info.queue_length, info.last_heart_beat = queue_length, time.time()
        logger.info(f"Receive heart beat. {worker_name}")
        return True

    def remove_stable_workers_by_expiration(self):
        cutoff = time.time() - CONTROLLER_HEART_BEAT_EXPIRATION
        for url, info in self.worker_info.copy().items():
            if info.check_heart_beat and info.last_heart_beat < cutoff:
                self.worker_info.pop(url, None)

    def worker_api_generate_stream(self, params):
        url = self.get_worker_address(params["model"])
        if not url:
            logger.info(f"no worker: {params['model']}")
            yield _error_chunk(2)
        try:
            stream = requests.post(f"{url}/worker_generate_stream", stream=True, timeout=5, json=params)
            yield from (line + b"\0" for line in stream.iter_lines(decode_unicode=False, delimiter=b"\0") if line)
        except requests.exceptions.RequestException:
            logger.info(f"worker timeout: {url}")
            yield _error_chunk(3)

    def worker_api_get_status(self):
        names = set()
        speed = queue = 0
        for url in list(self.worker_info):
            report = self.get_worker_status(url)
            if report is not None:
                names.update(report["model_names"])
                speed += report["speed"]
                queue += report["queue_length"]
        return dict(model_names=list(names), speed=speed, queue_length=queue)


def _error_chunk(code):
    return json.dumps(dict(text=server_error_msg, error_code=code)).encode() + b"\x00"


@app.post("/register_worker")
async def register_worker(request: Request):
    payload = await request.json()
    controller.register_worker(payload["worker_name"], payload["check_heart_beat"], payload.get("worker_status"))


@app.post("/refresh_all_workers")
async def refresh_all_workers():
    controller.refresh_all_workers()


@app.post("/list_models")
async def list_models():
    return dict(models=controller.list_models())


@app.post("/get_worker_address")
async def get_worker_address(request: Request):
    return dict(address=controller.get_worker_address((await request.json())["model"]))


@app.post("/receive_heart_beat")
async def receive_heart_beat(request: Request):
    body = await request.json()
    return dict(exist=controller.receive_heart_beat(body["worker_name"], body["queue_length"]))


@app.post("/worker_generate_stream")
async def worker_api_generate_stream(request: Request):
    return StreamingResponse(controller.worker_api_generate_stream(await request.json()))


@app.post("/worker_get_status")
async def worker_api_get_status(request: Request):
    return controller.worker_api_get_status()


if __name__ == "__main__":
    logger.info(f"args: {options}")
    controller = Controller(options.dispatch_method)
    uvicorn.run(app, host=options.host, port=options.port, log_level="info")
