"""Verbatim E2M1 code bytes and UE8M0 group scales of mxfp4_e2m1_g32_ue8m0 in block_scale_k32_v1.

Byte j of a row holds element 2j in its low nibble and element 2j + 1 in its high nibble (OCP MX).
value(n, k) = e2m1(code[n, k]) * 2 ** (scale[n, k // 32] - 127). Scale words are admitted in
[SCALE_MIN, SCALE_MAX] = [2, 252]: every nonzero value is then a normal BF16 number, from
0.5 * 2^-125 = 2^-126 to 6 * 2^125 = 1.5 * 2^127, so it is exact in BF16 and in FP32.
"""

from __future__ import annotations

from typing import Sequence

import torch

from ..layouts import block_scale_k32_geometry
from ._tensor_bytes import (
    Payload,
    _exact_uint8_matrix,
    _payload_length,
    _payload_tensor,
)

FORMAT = "mxfp4_e2m1_g32_ue8m0"
SCALE_MIN = 2
SCALE_MAX = 252

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def valid_mxfp4_scale_word(word: int) -> bool:
    """Return whether *word* is an admitted UE8M0 scale of mxfp4_e2m1_g32_ue8m0."""

    return type(word) is int and SCALE_MIN <= word <= SCALE_MAX


def validate_mxfp4_scales(scales: torch.Tensor) -> None:
    if bool(((scales < SCALE_MIN) | (scales > SCALE_MAX)).any()):
        raise ValueError(f"MXFP4 scales must be UE8M0 words in [{SCALE_MIN}, {SCALE_MAX}]")


def encode_mxfp4(code_bytes: torch.Tensor, scale_words: torch.Tensor, shape: Sequence[int]) -> bytes:
    """Copy packed E2M1 code bytes [N, K/2] and UE8M0 scale words [N, K/32] into their planes."""

    geometry = block_scale_k32_geometry(FORMAT, shape)
    codes = _exact_uint8_matrix(code_bytes, (geometry.n, geometry.k // 2), "MXFP4 code bytes")
    scales = _exact_uint8_matrix(scale_words, (geometry.n, geometry.groups_per_row), "MXFP4 scales")
    validate_mxfp4_scales(scales)
    payload = bytearray(geometry.payload_bytes)
    payload[: geometry.code_plane_bytes] = codes.numpy().tobytes()
    begin = geometry.scale_plane_offset
    payload[begin : begin + geometry.scale_plane_bytes] = scales.numpy().tobytes()
    return bytes(payload)


def decode_mxfp4_words(payload: Payload, shape: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the exact packed code bytes [N, K/2] and scale words [N, K/32] of a payload."""

    geometry = block_scale_k32_geometry(FORMAT, shape)
    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(f"MXFP4 payload has {_payload_length(payload)} bytes, expected {geometry.payload_bytes}")
    raw = _payload_tensor(payload, torch.device("cpu"))
    codes = raw[: geometry.code_plane_bytes].clone().reshape(geometry.n, geometry.k // 2)
    begin = geometry.scale_plane_offset
    scales = raw[begin : begin + geometry.scale_plane_bytes].clone().reshape(geometry.n, geometry.groups_per_row)
    validate_mxfp4_scales(scales)
    return codes, scales


def unpack_e2m1_codes(code_bytes: torch.Tensor) -> torch.Tensor:
    """Four-bit codes [N, K] of packed bytes [N, K/2], element 2j from the low nibble of byte j."""

    return torch.stack((code_bytes & 0xF, code_bytes >> 4), dim=-1).reshape(code_bytes.shape[0], -1)


def dequantize_mxfp4(payload: Payload, shape: Sequence[int], dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Reconstruct the MXFP4 matrix from its stored words (exact in FP32 and BF16)."""

    code_bytes, scales = decode_mxfp4_words(payload, shape)
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32)
    # 2 ** (s - 127) is the FP32 word with biased exponent s (a normal number for every admitted s).
    multipliers = (scales.to(torch.int32) << 23).view(torch.float32)
    values = table[unpack_e2m1_codes(code_bytes).long()] * multipliers.repeat_interleave(32, dim=1)
    return values.to(dtype)
