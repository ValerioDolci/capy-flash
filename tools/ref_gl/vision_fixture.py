"""Reference patch payloads, grids and prompt ids of Muse Glimmer images, for the C++ frontend tests.

Runs the Hugging Face processor of a Muse Glimmer 1.5 checkpoint (transformers with the
`muse_glimmer` model, torchvision) and writes one JSON file:

- `images`: small pattern images the C++ test builds as PPM, PGM or PAM (tests/models/vision/
  test_images.h, the formula of tools/ref_ink/vision_fixture.py), with the ceiling of merged tokens
  given to the processor, its grid in patches and the SHA-256 of its `pixel_values` rounded to BF16
  (raster order, little-endian). The processor gets the image already resized by Pillow, the
  resampler of the original model (`resized` below): torchvision's own Lanczos, the processor's,
  differs from it by a level or two in some pixels;
- `grids`: the processor's smart_resize over the image sizes of `sizes` below, as the SHA-256 of
  their uint32 (height, width) pairs in merged tokens, and the first ones in full; where it exceeds
  its own ceiling (a strip one token wide under a low ceiling) the long side is cut to it, as the
  engine does;
- `conversations`: chats with images, their messages and the processor's input ids.

Usage: python -I vision_fixture.py <checkpoint dir> <output json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoProcessor
from transformers.image_transforms import convert_to_rgb
from transformers.models.muse_glimmer.image_processing_muse_glimmer import smart_resize

CEILING = 4096
CELL = 28
# (name, width, height, kind, ceiling): shrunk, enlarged and unchanged sides, alpha, gray, a strip,
# a square whose two nearest grids are as near, an image over its ceiling.
PATTERNS = [
    ("rgb_100x100", 100, 100, "rgb", CEILING),
    ("rgba_41x97", 41, 97, "rgba", CEILING),
    ("gray_183x61", 183, 61, "gray", CEILING),
    ("rgb_56x84", 56, 84, "rgb", CEILING),
    ("rgb_7x5", 7, 5, "rgb", CEILING),
    ("rgba_700x30", 700, 30, "rgba", CEILING),
    ("rgb_640x427", 640, 427, "rgb", 64),
]
GRID_COUNT = 20000
GRIDS_IN_FULL = 48


def pattern(width: int, height: int, kind: str) -> Image.Image:
    y, x = np.mgrid[0:height, 0:width].astype(np.int64)
    channels = [(x * 37 + y * 11 + c * 71 + (x * y) % 13) & 255 for c in range(3)]
    if kind == "gray":
        return Image.fromarray(channels[0].astype(np.uint8), "L")
    if kind == "rgba":
        channels.append(((x * 7 + y * 3) % 5) * 255 // 4)
    return Image.fromarray(np.stack(channels, axis=-1).astype(np.uint8), "RGBA" if kind == "rgba" else "RGB")


def resized(image: Image.Image, ceiling: int) -> Image.Image:
    """`image` at the processor's size, the width first: Pillow 13 may start from the height."""
    rgb = Image.fromarray(convert_to_rgb(image, return_numpy=True))
    height, width = smart_resize(height=rgb.height, width=rgb.width, patch_size=CELL, max_tokens=ceiling)
    lanczos = Image.Resampling.LANCZOS
    return rgb.resize((width, rgb.height), lanczos).resize((width, height), lanczos)


def sizes(count: int):
    """(height, width, ceiling) triples from a 64-bit LCG: small, large, square and strip images."""
    state = 1

    def draw(bound: int) -> int:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return 1 + (state >> 33) % bound

    for i in range(count):
        height, width = draw((200, 4000, 6000, 12000)[i % 4]), draw((200, 4000, 6000, 100)[i % 4])
        if i % 4 == 2:
            width = height
        yield height, width, (CEILING, CEILING, 1024, 100, 1)[draw(5) - 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(args.checkpoint)

    sources = {name: pattern(width, height, kind) for name, width, height, kind, _ in PATTERNS}
    images = []
    for name, width, height, kind, ceiling in PATTERNS:
        source = resized(sources[name], ceiling)
        batch = processor.image_processor(images=[source], max_image_tokens=ceiling, return_tensors="pt")
        grid = batch["image_grid_thw"][0].tolist()[1:]
        assert [side * CELL // 2 for side in grid] == [source.height, source.width], name
        words = batch["pixel_values"].to(torch.bfloat16).contiguous().view(torch.int16).numpy().astype("<i2")
        images.append(
            {
                "name": name,
                "pattern": {"width": width, "height": height, "kind": kind},
                "ceiling": ceiling,
                "grid": grid,
                "payload_sha256": hashlib.sha256(words.tobytes()).hexdigest(),
            }
        )

    grids = []
    for height, width, ceiling in sizes(GRID_COUNT):
        pixels = smart_resize(height=height, width=width, patch_size=CELL, max_tokens=ceiling)
        rows, columns = (min(side // CELL, ceiling) for side in pixels)
        assert rows * columns <= ceiling, (height, width, ceiling, rows, columns)
        grids.append((height, width, ceiling, rows, columns))
    table = np.array([g[3:] for g in grids], dtype="<u4")

    def text(value: str) -> dict:
        return {"type": "text", "text": value}

    def image(name: str) -> dict:
        return {"type": "image", "name": name}

    call = {"id": "call_1", "type": "function", "function": {"name": "screenshot", "arguments": {"page": 2}}}
    chats = [
        ("one_image", [{"role": "user", "content": [image("rgb_100x100"), text("What is this?")]}]),
        ("image_alone", [{"role": "user", "content": [image("rgb_7x5")]}]),
        (
            "images_and_turns",
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [text("Compare "), image("rgba_41x97"), image("gray_183x61"), text(".")]},
                {"role": "assistant", "content": "They differ."},
                {"role": "user", "content": [text("The text <|patch|> is not an image."), image("rgb_56x84")]},
            ],
        ),
        (
            "tool_image",
            [
                {"role": "user", "content": "Look at page 2."},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "call_1", "content": [image("rgba_700x30"), text("page 2")]},
            ],
        ),
    ]
    conversations = []
    for name, messages in chats:
        parts = [part for m in messages if isinstance(m["content"], list) for part in m["content"]]
        used = [part["name"] for part in parts if part["type"] == "image"]
        plain = [
            {**m, "content": [{"type": "image"} if p["type"] == "image" else p for p in m["content"]]}
            if isinstance(m["content"], list)
            else m
            for m in messages
        ]
        kwargs = {"current_date": "2026-12-23"}
        rendered = processor.apply_chat_template(plain, add_generation_prompt=True, tokenize=False, **kwargs)
        result = processor(
            text=[rendered], images=[sources[n] for n in used], add_special_tokens=False, return_tensors="np"
        )
        ids = [int(v) for v in result["input_ids"][0]]
        conversations.append({"name": name, "messages": messages, "kwargs": kwargs, "ids": ids})

    fixture = {
        "source": {"transformers": transformers.__version__, "processor": type(processor).__name__},
        "images": images,
        "grids": {
            "count": GRID_COUNT,
            "sha256": hashlib.sha256(table.tobytes()).hexdigest(),
            "first": [list(g) for g in grids[:GRIDS_IN_FULL]],
        },
        "conversations": conversations,
    }
    lines = [f'"{key}":{json.dumps(value, separators=(",", ":"))}' for key, value in fixture.items()]
    args.output.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
    print(f"{len(images)} images, {GRID_COUNT} grids, {len(conversations)} conversations")


if __name__ == "__main__":
    main()
