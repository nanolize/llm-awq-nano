import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = .485, .456, .406
IMAGENET_STD = .229, .224, .225


def build_transform(input_size):
    from torchvision import transforms as T
    return T.Compose((T.Lambda(lambda image: image.convert("RGB") if image.mode != "RGB" else image),
                      T.Resize((input_size,) * 2, interpolation=T.InterpolationMode.BICUBIC),
                      T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)))


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    distance, grid = float("inf"), (1, 1)
    for w, h in target_ratios:
        delta = abs(w/h - aspect_ratio)
        if delta < distance or (delta == distance and 2*width*height > image_size**2*w*h):
            grid, distance = (w, h), delta
    return grid


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    sizes = range(1, max_num+1)
    grids = {(w, h) for w in sizes for h in sizes if min_num <= w*h <= max_num}
    grids = sorted(grids, key=lambda grid: grid[0]*grid[1])
    w, h = find_closest_aspect_ratio(image.width/image.height, grids, *image.size, image_size)
    step = image_size
    scaled = image.resize((w*step, h*step))
    tiles = [scaled.crop((x*step, y*step, (x+1)*step, (y+1)*step)) for y in range(h) for x in range(w)]
    if use_thumbnail and w*h != 1:
        tiles.append(image.resize((step, step)))
    return tiles


def _patches(image, size, limit, transform):
    tiles = dynamic_preprocess(image.convert("RGB"), max_num=limit, image_size=size, use_thumbnail=True)
    return torch.stack([transform(tile) for tile in tiles])


def load_image(image_file, input_size=448, max_num=12):
    return _patches(Image.open(image_file), input_size, max_num, build_transform(input_size))


def get_index(bound, fps, max_frame, first_idx=0, num_segments=32):
    start, end = bound or (-100000, 100000)
    low = max(first_idx, round(fps*start))
    width = (min(round(fps*end), max_frame) - low) / num_segments
    return (low + width/2 + np.rint(width*np.arange(num_segments))).astype(int)


def load_video(video_path, bound=None, input_size=448, max_num=1, num_segments=32):
    from decord import VideoReader, cpu
    reader = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    indices = get_index(bound, float(reader.get_avg_fps()), len(reader)-1, num_segments=num_segments)
    transform = build_transform(input_size)
    frames = [_patches(Image.fromarray(reader[int(i)].asnumpy()), input_size, max_num, transform) for i in indices]
    return frames, [len(frame) for frame in frames]
