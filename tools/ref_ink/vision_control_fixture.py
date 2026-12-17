"""Reference control tables of the Inkling 2 vision tower for the engine's CPU test.

For a fixed set of image grids (rows and columns of 20-pixel patches, both even) runs the two
functions the reference tower calls, `get_vision_interpolation_indices_and_weights` (bilinear,
align_corners=False, border, spatial merge 2, 32 x 32 position table) and
`get_vision_position_ids` (spatial merge 2), and writes one small JSON file with, per grid, the
SHA-256 of the three tables in the engine's layout (program/vision_control.h):

- taps: int32 [P, 4], each patch's four table rows;
- weights: the float32 bits [P, 4] of their weights;
- positions: int32 [2, 1 + P], axis-major (rows, then columns), the class token at (0, 0) and
  every patch at its 1-based (row, column), as the reference tower places them.

The smallest grids also carry the tables themselves. tests/models/inkling2/test_vision_control.cpp
reads the file and requires the same bytes.

Usage: python -I vision_control_fixture.py <output json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers.models.inkling2 import modeling_inkling2 as reference

MERGE = 2
POSITION_GRID = 32
# Rows x columns of patches: one tile, thin and flat strips, sides below, at and above the table's,
# odd numbers of tiles, and the largest images of the default ceiling (4096 merged tokens).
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
    taps, weights = reference.get_vision_interpolation_indices_and_weights(
        grid, num_grid_per_side=POSITION_GRID, mode="bilinear", align_corners=False, spatial_merge_size=MERGE
    )
    patch = reference.get_vision_position_ids(grid, MERGE)
    positions = torch.zeros(1 + rows * columns, 2, dtype=torch.int64)
    positions[1:] = patch + 1
    return {
        "taps": taps.to(torch.int32).numpy().astype("<i4"),
        "weights": weights.to(torch.float32).numpy().astype("<f4"),
        "positions": positions.t().contiguous().to(torch.int32).numpy().astype("<i4"),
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
            "sha256": {name: hashlib.sha256(table.tobytes()).hexdigest() for name, table in found.items()},
        }
        if rows * columns <= FULL_TABLES:
            case["taps"] = found["taps"].reshape(-1).tolist()
            case["weight_bits"] = found["weights"].view("<u4").reshape(-1).tolist()
            case["positions"] = found["positions"].reshape(-1).tolist()
        cases.append(json.dumps(case, separators=(",", ":")))
    args.output.write_text(
        f'{{"merge":{MERGE},"position_grid":{POSITION_GRID},"grids":[\n' + ",\n".join(cases) + "\n]}\n"
    )


if __name__ == "__main__":
    main()
