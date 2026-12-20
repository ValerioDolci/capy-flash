"""Mistral 5 representation recipe (``--recipe mistral5_nano``): nothing is requantized.

- Routed experts keep the checkpoint's MXFP4 words (``import_mxfp4``: E2M1 code bytes and UE8M0
  scales copied into ``mxfp4_e2m1_g32_ue8m0``, layout ``block_scale_k32_v1``). Each layer's experts
  form one parent per matrix, expert IDs in order: the up bank ``[E * I, L]`` and the down bank
  ``[E * L, I]``, expert ``e`` holding rows ``[e * I, (e + 1) * I)`` and ``[e * L, (e + 1) * L)``.
- The weights with a ``qscale_weight`` (attention, indexer query, shared expert, dense FFN, MTP
  stem) are stored as the MXFP8 words the reference quantizes at load time
  (``mistral5.mxfp8_from_qscale``, written by ``import_verbatim`` of ``mxfp8_e4m3fn_g32_ue8m0``).
- Every other parameter keeps its BF16 or FP32 words (the builder's direct formats).
- Parents read by one Linear: a GDP block's query, key, value, gate, decay and beta rows
  (``gdp/input``); an attention block's key and value rows (the one K/V head, replicated at tp 2,
  apart from the query rows that split by head); the indexer's key and head-weight rows
  (``indexer/key_weights``). The forward reads the rows of a parent through separate views, so a
  tensor-parallel shard of a parent may reorder its rows.

Every Use is ``A16Only``: activations stay 16-bit.
"""

from __future__ import annotations

from tools.artifact.codecs.mxfp4 import FORMAT as MXFP4, encode_mxfp4
from tools.artifact.layouts import block_scale_k32_geometry
from tools.convert.methods import PreparedMethod, PrepareRequest
from tools.convert.official_recipes import MXFP8, import_verbatim

LAYOUT = "block_scale_k32_v1"
_CHUNK_BYTES = 64 * 1024 * 1024
GDP_ROLES = ("query", "key", "value", "gate", "decay", "beta")


def import_mxfp4(request: PrepareRequest) -> PreparedMethod:
    """Copy MXFP4 checkpoint code bytes and UE8M0 scales into ``mxfp4_e2m1_g32_ue8m0``.

    Every input provides encoded MXFP4 rows; the parent is their row concatenation. Nothing is
    computed: the stored words are the checkpoint words, and the activations stay 16-bit.
    """
    format, shape = request.target.format, request.target.shape
    if format != MXFP4 or request.target.layout != LAYOUT or len(shape) != 2:
        raise ValueError(f"import_mxfp4 requires an {MXFP4} matrix in {LAYOUT}")
    if request.parameters:
        raise ValueError(f"{request.target.id}: import_mxfp4 accepts no numerical parameters")
    if request.row_offsets is None or request.row_offsets[-1] != shape[0]:
        raise ValueError(f"{request.target.id}: import_mxfp4 inputs must be complete rows of the parent")
    for item in request.inputs:
        if item.source.read_encoded is None:
            raise ValueError(f"{item.parameter}: encoded rows are unavailable")
        first = item.source.read_encoded(0, 1)
        if first.format != format:
            raise ValueError(f"{item.parameter}: source {first.format} differs from target {format}")
        for parameter, input_name in item.uses:
            if request.policies[(parameter, input_name)] != "A16Only":
                raise ValueError(f"{parameter}: {format} weights take 16-bit activations (A16Only)")
    n, k = shape
    geometry = block_scale_k32_geometry(MXFP4, shape)
    chunk = max(request.rows_per_chunk, _CHUNK_BYTES // (k // 2 + k // 32))

    def produce(output):
        # The bytes between and after the planes are zero.
        scales_end = geometry.scale_plane_offset + geometry.scale_plane_bytes
        for begin, end in (
            (geometry.code_plane_bytes, geometry.scale_plane_offset),
            (scales_end, geometry.payload_bytes),
        ):
            if begin < end:
                output.writer.write_zeros(output.object.id, begin, end - begin)
        for begin in range(0, n, chunk):
            end = min(n, begin + chunk)
            words = request.encoded_rows(begin, end)
            local = block_scale_k32_geometry(MXFP4, (end - begin, k))
            block = memoryview(encode_mxfp4(words.codes, words.scales, (end - begin, k)))
            output.write_bytes(begin * (k // 2), block[: local.code_plane_bytes])
            output.write_bytes(
                geometry.scale_plane_offset + begin * geometry.groups_per_row,
                block[local.scale_plane_offset : local.scale_plane_offset + local.scale_plane_bytes],
            )

    return request.job(produce=produce)


def _encoded_format(parameter) -> str | None:
    source = parameter.source
    return None if source.read_encoded is None else source.read_encoded(0, 1).format


def mistral5_nano(model, recipe, sources):
    del sources
    for names in model.packing_groups:
        if not all("/moe/experts/" in name for name in names):
            raise ValueError("Mistral 5 groups only expert banks")
        recipe.assign(names, format=MXFP4, layout=LAYOUT, method=import_mxfp4)
        recipe.group(names)
    grid = [
        name
        for name, parameter in model.parameters.items()
        if "/moe/experts/" not in name and _encoded_format(parameter) == MXFP8
    ]
    if grid:  # a vision-only model (add_vision.py) has none
        recipe.assign(grid, format=MXFP8, layout=LAYOUT, method=import_verbatim)
    prefixes = {
        name.rsplit("/", 2)[0]
        for name in model.parameters
        if name.endswith(("/gdp/query", "/attention/query")) and not name.startswith("vision/")
    }
    for prefix in sorted(prefixes):
        if prefix + "/gdp/query" in model.parameters:
            recipe.group([f"{prefix}/gdp/{role}" for role in GDP_ROLES])
        else:
            recipe.group([prefix + "/attention/key", prefix + "/attention/value"])
            recipe.group([prefix + "/indexer/key", prefix + "/indexer/head_weights"])
    # The vision tower (tools/convert/mistral5_vision.py): BF16, one q|k|v and one gate|up parent per block.
    for prefix in sorted(
        {
            name.rsplit("/attention/", 1)[0]
            for name in model.parameters
            if name.startswith("vision/layers/") and "/attention/" in name
        }
    ):
        recipe.group([prefix + "/attention/" + role for role in ("query", "key", "value")])
        recipe.group([prefix + "/mlp/gate", prefix + "/mlp/up"])
