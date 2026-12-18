"""MXFP4 (mxfp4_e2m1_g32_ue8m0 in block_scale_k32_v1): geometry and verbatim word codec.

The oracle decodes every element from the format definition, one Python scalar at a time; the
codec is only asked to place and return the exact words.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tools.artifact.codecs.mxfp4 import (
    SCALE_MAX,
    SCALE_MIN,
    decode_mxfp4_words,
    dequantize_mxfp4,
    encode_mxfp4,
    unpack_e2m1_codes,
    valid_mxfp4_scale_word,
)
from tools.artifact.formats import MXFP4_E2M1_G32_UE8M0, Mxfp4Format, decode_e2m1_word, get_format
from tools.artifact.layouts import block_scale_k32_geometry, encoded_size

MXFP4 = "mxfp4_e2m1_g32_ue8m0"
LAYOUT = "block_scale_k32_v1"


def _bytes(rows: int, columns: int, seed: int, *, low: int = 0, high: int = 256) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.integers(low, high, size=(rows, columns), dtype=np.uint8))


def _value(code_bytes: torch.Tensor, scales: torch.Tensor, row: int, column: int) -> float:
    byte = int(code_bytes[row, column // 2])
    code = byte & 0xF if column % 2 == 0 else byte >> 4
    return decode_e2m1_word(code) * 2.0 ** (int(scales[row, column // 32]) - 127)


def test_mxfp4_is_registered_in_block_scale_k32():
    assert get_format(MXFP4) is MXFP4_E2M1_G32_UE8M0
    assert MXFP4_E2M1_G32_UE8M0 == Mxfp4Format(MXFP4, 32)
    for layout in ("row_scale_v1", "block_scale_k16_m128x4_v1", "contiguous_le_v1"):
        with pytest.raises(ValueError, match="does not accept"):
            encoded_size(layout, MXFP4, (4, 64))


def test_mxfp4_geometry_matches_the_layout_definition():
    # One routed expert of Mistral 5 Nano: up [4096, 768] and down [768, 4096].
    for shape in ((4096, 768), (768, 4096)):
        g = block_scale_k32_geometry(MXFP4, shape)
        assert (g.code_plane_bytes, g.scale_plane_offset, g.scale_plane_bytes) == (1_572_864, 1_572_864, 98_304)
        assert g.groups_per_row == shape[1] // 32
        assert g.payload_bytes == 1_671_168 == encoded_size(LAYOUT, MXFP4, shape)
    assert 2 * (1_572_864 + 98_304) == 3_342_336
    # The layer banks [512 * 4096, 768] and [512 * 768, 4096].
    up = block_scale_k32_geometry(MXFP4, (512 * 4096, 768))
    down = block_scale_k32_geometry(MXFP4, (512 * 768, 4096))
    assert up.code_plane_bytes == down.code_plane_bytes == 512 * 1_572_864
    assert up.scale_plane_bytes == down.scale_plane_bytes == 512 * 98_304
    assert up.scale_plane_offset == up.code_plane_bytes
    odd = block_scale_k32_geometry(MXFP4, (3, 32))
    assert (odd.code_plane_bytes, odd.scale_plane_offset, odd.payload_bytes) == (48, 256, 259)
    with pytest.raises(ValueError, match="divisible by 32"):
        block_scale_k32_geometry(MXFP4, (4, 48))


def test_mxfp4_words_are_copied_verbatim_and_dequantize_exactly():
    n, k = 5, 96
    codes = _bytes(n, k // 2, 1)
    scales = _bytes(n, k // 32, 2, low=SCALE_MIN, high=SCALE_MAX + 1)
    scales[0, 0], scales[1, 1], scales[2, 2] = SCALE_MIN, SCALE_MAX, 127
    payload = encode_mxfp4(codes, scales, (n, k))
    assert payload[: n * k // 2] == codes.numpy().tobytes()
    assert payload[n * k // 2 : 256] == bytes(256 - n * k // 2)
    assert payload[256:] == scales.numpy().tobytes()
    decoded_codes, decoded_scales = decode_mxfp4_words(payload, (n, k))
    assert torch.equal(decoded_codes, codes) and torch.equal(decoded_scales, scales)
    for dtype in (torch.float64, torch.float32, torch.bfloat16):
        values = dequantize_mxfp4(payload, (n, k), dtype)
        for row in range(n):
            for column in range(k):
                expected = _value(codes, scales, row, column)
                got = values[row, column].item()
                assert got == expected and np.signbit(got) == np.signbit(expected), (dtype, row, column)


def test_mxfp4_element_2j_is_the_low_nibble_of_byte_j():
    codes = torch.tensor([[0x72] + [0] * 15], dtype=torch.uint8)
    unpacked = unpack_e2m1_codes(codes)
    assert unpacked[0, :2].tolist() == [0x2, 0x7]
    values = dequantize_mxfp4(encode_mxfp4(codes, torch.tensor([[127]], dtype=torch.uint8), (1, 32)), (1, 32))
    assert values[0, :2].tolist() == [1.0, 6.0]


def test_mxfp4_decodes_exactly_at_the_ends_of_the_scale_domain():
    # Every code at the smallest and largest admitted scale: the extremes are the BF16 normals
    # +-2^-126 (code 1 at s = 2) and +-1.5 * 2^127 (code 7 at s = 252); zeros keep their sign.
    codes = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 2] * 2, dtype=torch.uint8)
    scales = torch.tensor([[SCALE_MIN], [SCALE_MAX]], dtype=torch.uint8)
    payload = encode_mxfp4(codes, scales, (2, 32))
    values = dequantize_mxfp4(payload, (2, 32), torch.bfloat16)
    bits = values.view(torch.int16).to(torch.int32) & 0xFFFF
    for row, s in enumerate((SCALE_MIN, SCALE_MAX)):
        for code in range(16):
            expected = decode_e2m1_word(code) * 2.0 ** (s - 127)
            word = int(bits[row, code])
            assert values[row, code].item() == expected, (s, code)
            assert word >> 15 == code >> 3, (s, code)
            exponent = (word >> 7) & 0xFF
            assert exponent == 0 if code & 7 == 0 else 1 <= exponent <= 254, (s, code)
    assert int(bits[0, 1]) == 0x0080 and int(bits[0, 9]) == 0x8080
    assert int(bits[1, 7]) == 0x7F40 and int(bits[1, 15]) == 0xFF40
    assert int(bits[0, 0]) == 0x0000 and int(bits[1, 8]) == 0x8000


@pytest.mark.parametrize("word", [0, 1, 253, 254, 255])
def test_mxfp4_rejects_scales_outside_the_domain(word):
    assert not valid_mxfp4_scale_word(word)
    codes = torch.zeros((1, 16), dtype=torch.uint8)
    with pytest.raises(ValueError, match="UE8M0 words in"):
        encode_mxfp4(codes, torch.full((1, 1), word, dtype=torch.uint8), (1, 32))
    payload = bytearray(encode_mxfp4(codes, torch.full((1, 1), 127, dtype=torch.uint8), (1, 32)))
    payload[256] = word
    with pytest.raises(ValueError, match="UE8M0 words in"):
        decode_mxfp4_words(bytes(payload), (1, 32))


def test_mxfp4_admits_every_scale_inside_the_domain():
    assert all(valid_mxfp4_scale_word(word) for word in range(SCALE_MIN, SCALE_MAX + 1))
    assert (SCALE_MIN, SCALE_MAX) == (2, 252)
