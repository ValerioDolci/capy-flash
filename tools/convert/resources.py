"""Select final resource bytes and derive the tokenizer's public token domain."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

TEXT_RESOURCES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)
VISION_RESOURCES = ("preprocessor_config.json", "video_preprocessor_config.json")
# A release whose root tokenizer is not a Hugging Face tokenizer.json (Qwen4) keeps one, with its
# tokenizer_config.json, in this directory.
TOKENIZER_COMPAT_DIR = "tokenizer-compat"
_TOKENIZER_ROLES = ("tokenizer.json", "tokenizer_config.json")

_QWEN35_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_QWEN2_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def token_domain(tokenizer: dict, config: dict, vocab_size: int) -> tuple[int, tuple[int, ...]]:
    ids: dict[int, str] = {}
    special: dict[int, bool] = {}

    def add(index: object, content: object) -> None:
        if type(index) is not int or not 0 <= index < vocab_size or not isinstance(content, str):
            raise ValueError(f"invalid tokenizer entry id={index!r}, content={content!r}")
        if index in ids and ids[index] != content:
            raise ValueError(f"tokenizer resources disagree about token {index}")
        ids[index] = content

    def add_special(index: int, token: dict) -> None:
        flag = token.get("special", False)
        if type(flag) is not bool:
            raise ValueError(f"token {index}: special must be boolean")
        if index in special and special[index] != flag:
            raise ValueError(f"tokenizer resources disagree about token {index} special flag")
        special[index] = flag

    model = tokenizer.get("model", {})
    vocabulary = model.get("vocab")
    if not isinstance(vocabulary, dict):
        raise ValueError("tokenizer model must provide a vocabulary mapping")
    for token, index in vocabulary.items():
        add(index, token)
    for token in tokenizer.get("added_tokens", []):
        add(token["id"], token["content"])
        add_special(token["id"], token)
    for raw_id, token in config.get("added_tokens_decoder", {}).items():
        index = int(raw_id)
        add(index, token["content"])
        add_special(index, token)
    if not ids or set(ids) != set(range(max(ids) + 1)):
        raise ValueError("this tokenizer requires a contiguous public token ID domain")
    return len(ids), tuple(sorted(index for index, flag in special.items() if flag))


def _validate_qwen_split(tokenizer: dict, config: dict) -> None:
    if config.get("pretokenize_regex") != _QWEN35_SPLIT_PATTERN:
        return
    model = tokenizer["model"]
    if model.get("type") != "BPE" or len(model["vocab"]) != 248044:
        return
    # Identify the Qwen3.5 vocabulary by its size and control-token IDs, not the checkpoint name.
    added = {token["content"]: token["id"] for token in tokenizer.get("added_tokens", [])}
    if any(
        added.get(token) != index for index, token in enumerate(("<|endoftext|>", "<|im_start|>", "<|im_end|>"), 248044)
    ):
        return
    match tokenizer.get("pre_tokenizer"):
        case {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel"},
            ],
        } if pattern == _QWEN2_SPLIT_PATTERN:
            raise ValueError(
                "tokenizer.json uses a Qwen2 Split pattern with a Qwen3.5 vocabulary, but "
                "tokenizer_config.json pretokenize_regex specifies Qwen3.5. "
                "Download the official tokenizer files for the base model and replace both using "
                "--resource tokenizer.json=/path/to/tokenizer.json and "
                "--resource tokenizer_config.json=/path/to/tokenizer_config.json."
            )


def tokenizer_dir(model_dir: Path) -> Path:
    """The root, or tokenizer-compat/ when only it has a tokenizer.json (both tokenizer files come
    from the same directory, so their added tokens agree)."""
    compat = model_dir / TOKENIZER_COMPAT_DIR
    if not (model_dir / "tokenizer.json").is_file() and (compat / "tokenizer.json").is_file():
        return compat
    return model_dir


def chat_template_path(model_dir: Path, tokenizer_dir: Path) -> Path | None:
    """chat_template.jinja at the root, then beside the selected tokenizer; None selects the
    chat_template field of tokenizer_config.json."""
    for directory in (model_dir, tokenizer_dir):
        if (directory / "chat_template.jinja").is_file():
            return directory / "chat_template.jinja"
    return None


def _tokenizer_config_template(config: dict) -> bytes:
    template = config.get("chat_template")
    if isinstance(template, list):
        template = next(
            (item.get("template") for item in template if isinstance(item, dict) and item.get("name") == "default"),
            None,
        )
    if not isinstance(template, str) or not template:
        raise ValueError(
            "the checkpoint has no chat template (chat_template.jinja at its root or in "
            f"{TOKENIZER_COMPAT_DIR}/, or a chat_template string in tokenizer_config.json); select one "
            "with --resource chat_template.jinja=/path/to/template.jinja (Qwen4: "
            "tools/chat_templates/qwen4.jinja)"
        )
    return template.encode("utf-8")


def load_resources(
    model_dir: Path,
    *,
    vocab_size: int,
    vision_config: Mapping[str, int] | None = None,
    overrides: Mapping[str, str | Path] | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, bytes], int, tuple[int, ...]]:
    overrides = {} if overrides is None else dict(overrides)
    roles = {"text": TEXT_RESOURCES}
    if vision_config is not None:
        roles["vision"] = VISION_RESOURCES
    allowed = {role for names in roles.values() for role in names}
    if overrides.keys() - allowed:
        raise ValueError(f"resource overrides have no selected consumer: {sorted(overrides.keys() - allowed)}")
    references: dict[str, dict[str, str]] = {}
    payloads: dict[str, bytes] = {}
    parsed: dict[str, dict] = {}
    tokenizer_root = tokenizer_dir(model_dir)
    for component, names in roles.items():
        references[component] = {}
        for role in names:
            if role in overrides:
                path = Path(overrides[role])
            elif role in _TOKENIZER_ROLES:
                path = tokenizer_root / role
            elif role == "chat_template.jinja":
                path = chat_template_path(model_dir, tokenizer_root)
            else:
                path = model_dir / role
            if path is None:
                data = _tokenizer_config_template(parsed["tokenizer_config.json"])
            else:
                data = path.read_bytes()
            if not data:
                raise ValueError(f"{path}: resource is empty")
            text = data.decode("utf-8")
            if role.endswith(".json"):
                value = json.loads(text)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}: resource must contain a JSON object")
                parsed[role] = value
                if component == "vision":
                    for field, config_field in (
                        ("patch_size", "patch_size"),
                        ("temporal_patch_size", "temporal_patch_size"),
                        ("merge_size", "spatial_merge_size"),
                    ):
                        if type(value.get(field)) is not int or value[field] != vision_config[config_field]:
                            raise ValueError(f"{path}: {field} differs from Vision config")
            object_id = f"resource/{component}/{role}"
            references[component][role] = object_id
            payloads[object_id] = data
    count, special = token_domain(parsed["tokenizer.json"], parsed["tokenizer_config.json"], vocab_size)
    _validate_qwen_split(parsed["tokenizer.json"], parsed["tokenizer_config.json"])
    return references, payloads, count, special
