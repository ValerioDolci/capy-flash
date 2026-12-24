"""The Muse Glimmer 1.5 path of add_vision.py: the BF16 tower of the checkpoint at a pinned revision.

The tower is the 809 ``model.vision_*`` tensors of the BF16 checkpoint, one interval of 3,843,691,520
bytes of model-00012-of-00012.safetensors, not the quantised tower of the NVFP4 serving package; the
vision component is built from it by tools/convert/glimmer_vision.py.
"""

from __future__ import annotations

from pathlib import Path

from tools.artifact.reader import Artifact
from tools.capy_flash.checkpoint_tower import Tower, add_checkpoint_tower
from tools.convert.glimmer import text_config
from tools.convert.glimmer_vision import PREFIX, add_vision, glimmer_vision, vision_config, vision_tensors

REPO = "meta-models/Muse-Glimmer-1.5-30B"
REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
HEADER_SHA256 = "4d9d012a31e48a771ce41b4b50408c76ba601f37cb05826b5816f0fa8f442a47"
TOWER_SHA256 = "6a0bafa2cb161171801579cbcfbafc84b1f6d2927d6d1e77dbcde7b98f72457f"


def add_tower(text: Artifact, directory: Path | None, out_entry: Path) -> None:
    tower = Tower(
        repo=REPO,
        revision=REVISION,
        header_sha256=HEADER_SHA256,
        tower_sha256=TOWER_SHA256,
        prefix=PREFIX,
        text_config=text_config,
        vision_config=vision_config,
        tensors=vision_tensors,
        add_vision=add_vision,
        recipe=glimmer_vision,
        default_name="muse-glimmer",
    )
    add_checkpoint_tower(tower, text, directory, out_entry)
