"""The Inkling 2 Mini path of add_vision.py: the BF16 tower of the checkpoint at a pinned revision.

The tower is the checkpoint's 422 ``model.visual.*`` tensors, one interval of 636,512,256 bytes of
model-00001-of-00001.safetensors (the same file in every revision since the upload); the vision
component is built from it by tools/convert/inkling2.py's add_vision, the function a full conversion
uses.
"""

from __future__ import annotations

from pathlib import Path

from tools.artifact.reader import Artifact
from tools.capy_flash.checkpoint_tower import Tower, add_checkpoint_tower
from tools.convert.inkling2 import VISION_PREFIX, add_vision, text_config, vision_config, vision_tensors
from tools.convert.inkling2_recipes import inkling2_mini

REPO = "thinkingmachines/Inkling-2-Mini"
REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
HEADER_SHA256 = "4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2"
TOWER_SHA256 = "428f80d06f99ac91663c9ac9f9d4668db754466b9c747abdae2e7eddf3a26580"


def add_tower(text: Artifact, directory: Path | None, out_entry: Path) -> None:
    hidden_size = text.directory.components["text"]["config"]["hidden_size"]
    tower = Tower(
        repo=REPO,
        revision=REVISION,
        header_sha256=HEADER_SHA256,
        tower_sha256=TOWER_SHA256,
        prefix=VISION_PREFIX,
        text_config=text_config,
        vision_config=lambda source: vision_config(source, hidden_size),
        tensors=vision_tensors,
        add_vision=add_vision,
        recipe=inkling2_mini,
        default_name="inkling-2-mini",
    )
    add_checkpoint_tower(tower, text, directory, out_entry)
