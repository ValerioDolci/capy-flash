"""Reference patch payloads and prompt ids of Inkling 2 images, for the C++ frontend tests.

Runs the Hugging Face processor of an Inkling 2 Mini checkpoint (transformers with the `inkling2`
model, torchvision) on small images and writes, next to a lossless WebP it creates, one JSON file:

- `images`: per image its source (a pattern the C++ test builds as PPM, PGM or PAM, or the WebP
  file), the processor's `image_grid_thw` and the SHA-256 of the patch rows the tower embeds: the
  processor's `pixel_values` rounded to BF16 (`Inkling2VisionModel.forward`) and cut into 20-pixel
  sub-patches (`Inkling2VisionEmbeddings.forward`), little-endian;
- `conversations`: chats with images, their messages and the processor's input ids, where every
  image placeholder is expanded to the image's merged tokens.

Pattern pixels (the same formula in tests/models/inkling2/vision_fixture.h):
channel c of pixel (x, y) is (x * 37 + y * 11 + c * 71 + (x * y) % 13) & 255, gray uses c = 0,
and alpha is ((x * 7 + y * 3) % 5) * 255 // 4.

Usage: python vision_fixture.py <checkpoint dir> <output dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

WEBP = "vision_fixture.webp"
PATTERNS = [
    ("rgb_40x40", 40, 40, "rgb"),
    ("rgba_41x97", 41, 97, "rgba"),
    ("gray_83x61", 83, 61, "gray"),
]


def pattern(width: int, height: int, kind: str):
    import numpy as np
    from PIL import Image

    y, x = np.mgrid[0:height, 0:width].astype(np.int64)
    channels = [(x * 37 + y * 11 + c * 71 + (x * y) % 13) & 255 for c in range(3)]
    if kind == "gray":
        return Image.fromarray(channels[0].astype(np.uint8), "L")
    if kind == "rgba":
        channels.append(((x * 7 + y * 3) % 5) * 255 // 4)
    return Image.fromarray(np.stack(channels, axis=-1).astype(np.uint8), "RGBA" if kind == "rgba" else "RGB")


def payload_sha256(image_processor, image) -> tuple[list[int], str]:
    import torch

    features = image_processor(images=[image], return_tensors="pt")
    pixel_values = features["pixel_values"].to(torch.bfloat16)
    patches = pixel_values.reshape(-1, 2, 20, 2, 20, pixel_values.shape[-1]).transpose(2, 3)
    patches = patches.reshape(-1, 3 * 20 * 20).contiguous()
    raw = patches.view(torch.int16).numpy().astype("<i2").tobytes()
    return [int(v) for v in features["image_grid_thw"][0]], hashlib.sha256(raw).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("output_dir")
    args = parser.parse_args()

    import transformers
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.checkpoint)
    output = Path(args.output_dir)
    sources = {name: pattern(width, height, kind) for name, width, height, kind in PATTERNS}
    pattern(57, 45, "rgba").save(output / WEBP, "WEBP", lossless=True, exact=True)
    sources["webp_57x45"] = Image.open(output / WEBP)

    images = []
    for name, image in sources.items():
        grid, digest = payload_sha256(processor.image_processor, image)
        entry = {"name": name}
        if name in {p[0] for p in PATTERNS}:
            _, width, height, kind = next(p for p in PATTERNS if p[0] == name)
            entry["pattern"] = {"width": width, "height": height, "kind": kind}
        else:
            entry["file"] = WEBP
        entry["grid"] = grid
        entry["payload_sha256"] = digest
        images.append(entry)

    def text(value: str) -> dict:
        return {"type": "text", "text": value}

    def image(name: str) -> dict:
        return {"type": "image", "name": name}

    chats = [
        ("one_image", [{"role": "user", "content": [image("rgb_40x40"), text("What is this?")]}]),
        (
            "images_and_turns",
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [text("Compare"), image("rgba_41x97"), text("with"), image("gray_83x61")]},
                {"role": "assistant", "content": "They differ."},
                {"role": "user", "content": [image("webp_57x45")]},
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
        rendered = processor.apply_chat_template(plain, add_generation_prompt=True, tokenize=False)
        result = processor(text=[rendered], images=[sources[n] for n in used], return_tensors="np")
        ids = [int(v) for v in result["input_ids"][0]]
        conversations.append({"name": name, "messages": messages, "ids": ids})

    fixture = {
        "source": {"transformers": transformers.__version__, "processor": type(processor).__name__},
        "images": images,
        "conversations": conversations,
    }
    (output / "vision_fixture.json").write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8")
    print(f"{len(images)} images, {len(conversations)} conversations -> {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
