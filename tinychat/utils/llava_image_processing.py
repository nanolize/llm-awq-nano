# Copyright 2023 Haotian Liu
# SPDX-License-Identifier: Apache-2.0

import base64
from io import BytesIO
import os
import shlex
import requests
from PIL import Image
import torch


def load_image_from_base64(image):
    data = base64.b64decode(image)
    return Image.open(BytesIO(data))


def load_image(image_file):
    source = BytesIO(requests.get(image_file).content) if image_file.startswith(("http://", "https://")) else image_file
    return Image.open(source).convert("RGB")


def load_images(image_files):
    return list(map(load_image, image_files))


def vis_images(image_files):
    args = ["termvisage", "--query-timeout", "1"]
    if len(image_files) == 1:
        args.extend([image_files[0], "-H", "left", "--height", "12"])
    else:
        montage = ["convert"]
        for i, file in enumerate(image_files):
            montage.extend(["(", file, "-background", "none", "-resize", "x500"])
            if i:
                montage.extend(["-splice", "100x0"])
            montage.append(")")
        os.system(shlex.join(montage + ["+append", ".vis.jpg"]))
        args.extend([".vis.jpg", "-H", "left"])
    os.system(shlex.join(args))


def expand2square(pil_img, background_color):
    w, h = pil_img.size
    if w == h:
        return pil_img
    side = max(w, h)
    canvas = Image.new(pil_img.mode, (side, side), background_color)
    canvas.paste(pil_img, ((side-w)//2, (side-h)//2))
    return canvas


def process_images(images, image_processor, model_cfg):
    intern = "intern" in type(image_processor).__name__.lower()
    if getattr(model_cfg, "image_aspect_ratio", None) != "pad":
        pixels = image_processor(images, return_tensors="pt")["pixel_values"]
        return [row[None] for row in pixels] if intern else pixels
    color = tuple(int(255 * channel) for channel in image_processor.image_mean)
    batch = []
    for image in images:
        row = image_processor.preprocess(expand2square(image, color), return_tensors="pt")["pixel_values"][0]
        batch.append(row[None] if intern else row)
    return torch.stack(batch) if all(t.shape == batch[0].shape for t in batch) else batch
