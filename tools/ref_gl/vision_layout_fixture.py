"""Reference control tables of Muse Glimmer 1.5's image tower for the engine's CPU test.

For a fixed set of image grids (rows and columns of 14-pixel patches, both even) runs the functions
the reference tower calls (get_vision_interpolation_indices_and_weights with its bilinear,
zero-padded, align_corners=False arguments, get_vision_position_ids, get_vision_window_index and
the pixel shuffle's index) and writes one small JSON file with, per grid, the SHA-256 of four
tables, every patch at its raster index:

- taps: int32 [P, 4], the patch's four table rows;
- weights: the float32 bits [P, 4] of their weights;
- positions: int32 [P, 2], the rotary position (column, row), 1-based;
- windows: int32 [P], the smallest raster index of the patch's window;
- blocks: int32 [P], the raster indices of the merged tokens' patches, four per token.

The smallest grids also carry the tables themselves. tests/models/glimmer/test_vision_layout.cpp
reads the file and requires the same bytes. The transformers used must read the position table by
(row, column) (tools/ref_gl/vision_ref.py).

Usage: python -I vision_layout_fixture.py <output json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import vision_utils
from transformers.models.muse_glimmer import modeling_muse_glimmer as reference

MERGE = 2
POSITION_GRID = 32
PATCH = 14
# Rows x columns of patches: one block, thin and flat strips, sides below, at and just above the
# window's 32, several windows with narrow last ones, and the largest images (4096 merged tokens).
GRIDS = [
    (2, 2),
    (2, 4),
    (4, 2),
    (6, 10),
    (32, 32),
    (34, 30),
    (64, 64),
    (2, 200),
    (200, 2),
    (82, 122),
    (128, 128),
    (96, 170),
]
FULL_TABLES = 24  # patches up to which the tables are written out too


def tables(rows: int, columns: int) -> dict[str, np.ndarray]:
    grid = torch.tensor([[1, rows, columns]])
    taps, weights = vision_utils.get_vision_interpolation_indices_and_weights(
        grid,
        num_grid_per_side=POSITION_GRID,
        mode="bilinear",
        align_corners=False,
        spatial_merge_size=1,
        padding="zeros",
    )
    positions = vision_utils.get_vision_position_ids(grid, spatial_merge_size=1).flip(-1) + 1
    index, bounds = vision_utils.get_vision_window_index(
        grid, spatial_merge_size=1, window_size=POSITION_GRID * PATCH, patch_size=PATCH
    )
    windows = torch.zeros(rows * columns, dtype=torch.int64)
    for begin, end in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        windows[index[begin:end]] = index[begin:end].min()
    return {
        "taps": taps.to(torch.int32).numpy().astype("<i4"),
        "weights": weights.to(torch.float32).numpy().astype("<f4"),
        "positions": positions.to(torch.int32).numpy().astype("<i4"),
        "windows": windows.to(torch.int32).numpy().astype("<i4"),
        "blocks": reference.get_vision_pixel_shuffle_index(grid, MERGE).to(torch.int32).numpy().astype("<i4"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = []
    for rows, columns in GRIDS:
        found = tables(rows, columns)
        case = {
            "rows": rows,
            "columns": columns,
            "sha256": {
                name: hashlib.sha256(np.ascontiguousarray(t).tobytes()).hexdigest() for name, t in found.items()
            },
        }
        if rows * columns <= FULL_TABLES:
            for name, table in found.items():
                key = "weight_bits" if name == "weights" else name
                case[key] = np.ascontiguousarray(table).view("<u4" if name == "weights" else "<i4").reshape(-1).tolist()
        cases.append(json.dumps(case, separators=(",", ":")))
    args.output.write_text('{"grids":[\n' + ",\n".join(cases) + "\n]}\n")


if __name__ == "__main__":
    main()
