# Copyright 2023 Haotian Liu (LLaVA).
# SPDX-License-Identifier: Apache-2.0
import logging
import os
import sys
from logging.handlers import TimedRotatingFileHandler

import requests

LOGDIR = "."
server_error_msg = "**NETWORK ERROR DUE TO HIGH TRAFFIC. PLEASE REGENERATE OR REFRESH THIS PAGE.**"
moderation_msg = "YOUR INPUT VIOLATES OUR CONTENT MODERATION GUIDELINES. PLEASE TRY AGAIN."
handler = None


class StreamToLogger:
    def __init__(self, logger, log_level=logging.INFO):
        self.terminal, self.logger, self.log_level = sys.stdout, logger, log_level
        self.linebuf = ""

    def __getattr__(self, attr):
        return getattr(self.terminal, attr)

    def write(self, buf):
        parts = (self.linebuf + buf).splitlines(keepends=True)
        self.linebuf = ""
        for part in parts:
            if part.endswith("\n"):
                self.logger.log(self.log_level, part.rstrip())
            else:
                self.linebuf += part

    def flush(self):
        if self.linebuf:
            self.logger.log(self.log_level, self.linebuf.rstrip())
            self.linebuf = ""


def build_logger(logger_name, logger_filename):
    global handler
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=logging.INFO)
    root.handlers[0].setFormatter(fmt)
    for channel, severity in (("stdout", logging.INFO), ("stderr", logging.ERROR)):
        sink = logging.getLogger(channel)
        sink.setLevel(severity)
        setattr(sys, channel, StreamToLogger(sink, severity))
    result = logging.getLogger(logger_name)
    result.setLevel(logging.INFO)
    if handler is None:
        os.makedirs(LOGDIR, exist_ok=True)
        handler = TimedRotatingFileHandler(os.path.join(LOGDIR, logger_filename), "D", encoding="UTF-8", utc=True)
        handler.setFormatter(fmt)
        for sink in tuple(root.manager.loggerDict.values()):
            if isinstance(sink, logging.Logger):
                sink.addHandler(handler)
    return result


def disable_torch_init():
    import torch
    for layer in (torch.nn.LayerNorm, torch.nn.Linear):
        layer.reset_parameters = lambda self: None


def violates_moderation(text):
    key = os.environ["OPENAI_API_KEY"]
    body = '{"input": "' + text.replace("\n", "") + '"}'
    try:
        result = requests.post("https://api.openai.com/v1/moderations",
                               headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                               data=body.encode(), timeout=5)
        return result.json()["results"][0]["flagged"]
    except (requests.exceptions.RequestException, KeyError):
        return False


def pretty_print_semaphore(semaphore):
    return "None" if semaphore is None else "Semaphore(value={}, locked={})".format(semaphore._value, semaphore.locked())
