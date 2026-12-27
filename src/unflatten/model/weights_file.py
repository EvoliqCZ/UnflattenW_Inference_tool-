"""One weights payload, in `.pt` or safetensors, with the same meaning.

A payload is a flat dict of tensors, or a dict whose values are dicts of tensors or JSON values.
In a safetensors file a tensor is stored as `<group>/<name>` (group empty for a flat payload) and
everything else as canonical JSON in the metadata entry `unflatten.payload`. Group and tensor names
must not contain `/`, so a stored key has exactly one reading. The same payload gives the same
bytes.

A converted file has another sha256 than its `.pt` original. Where the original's sha256 is pinned,
`SAFETENSORS_OF` names the converted file's, and `origin_sha256` answers with the original's: the
part keeps its name. A file the table does not list is named by its own sha256."""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

#: sha256 of a `.pt` file -> sha256 of its safetensors conversion, bare hex.
SAFETENSORS_OF: dict[str, str] = {
    # visual compressor (DEC-095, step 2 000)
    "13cf6fb77c7c2479ea7fe22ecd210c29ddfdf3fb141ae2a215d3159382d7ece0": (
        "34ae5664b501ca26a3004fe1d3112f30bab24488bd78afba894960a4debd376c"
    ),
    # table reader (DEC-092, arm L)
    "2e20f4eee88d6915c636fee198dae00dcdd444ce323cc7cec091e803f51b944f": (
        "cb0109c8fe73424dedc1c57d9363b95377d1296494be0d865e386e5aa122d114"
    ),
    # layout expert (DEC-094, ema-45000)
    "fe0ae1d2b7357226de8a4391093767d34e09e02658645dd03e4d902ddff9abd6": (
        "d70186716eb23171e3857070b353abfb7013f859678b960f3ab2ec54439644bb"
    ),
}

_SUFFIX: Final = ".safetensors"
_PAYLOAD_KEY: Final = "unflatten.payload"
_SEP: Final = "/"


class WeightsFileInvalid(ValueError):
    """A payload or a weights file that cannot be written or read unambiguously."""


def resolve(pt_path: Path) -> Path:
    """The safetensors file beside `pt_path` when only that one exists, else `pt_path`."""
    pt_path = Path(pt_path)
    if pt_path.suffix != ".pt":
        return pt_path
    converted = pt_path.with_suffix(_SUFFIX)
    if not converted.exists():
        return pt_path
    if pt_path.exists():
        raise WeightsFileInvalid(
            f"both {pt_path.name} and {converted.name} exist in {pt_path.parent}: keep one"
        )
    return converted


def origin_sha256(path: Path) -> str:
    """sha256 of the file; for a conversion listed in `SAFETENSORS_OF`, its original's."""
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.suffix == _SUFFIX:
        for original, converted in SAFETENSORS_OF.items():
            if converted == digest:
                return original
    return digest


def save(payload: Mapping, path: Path) -> None:
    """Write `payload` as safetensors. Nothing is written when it is refused."""
    import torch
    from safetensors import SafetensorError
    from safetensors.torch import save_file

    tensors: dict[str, Any] = {}

    def add(group: str, name: object, tensor: Any) -> None:
        if not isinstance(name, str) or _SEP in name:
            raise WeightsFileInvalid(f"tensor name {name!r} must be a string without '{_SEP}'")
        if tensor.layout != torch.strided:
            raise WeightsFileInvalid(f"tensor {name!r} is not a dense tensor")
        # a copy of its own: contiguous, and sharing storage with no other entry
        tensors[f"{group}{_SEP}{name}"] = (
            tensor.detach().to("cpu").clone(memory_format=torch.contiguous_format)
        )

    rest: dict[str, Any] = {}
    if payload and all(isinstance(v, torch.Tensor) for v in payload.values()):
        for name, tensor in payload.items():
            add("", name, tensor)
    else:
        for key, value in payload.items():
            is_group = (
                isinstance(value, Mapping)
                and bool(value)
                and all(isinstance(v, torch.Tensor) for v in value.values())
            )
            if not is_group:
                _require_json(value, repr(key))
                rest[key] = value
                continue
            if not isinstance(key, str) or not key or _SEP in key:
                raise WeightsFileInvalid(f"group name {key!r} must be non-empty, without '{_SEP}'")
            for name, tensor in value.items():
                add(key, name, tensor)
    _require_json(rest, "payload")
    text = json.dumps(rest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    try:
        save_file(tensors, path, metadata={_PAYLOAD_KEY: text})
    except (KeyError, SafetensorError) as exc:  # KeyError: a dtype safetensors has no name for
        raise WeightsFileInvalid(f"cannot write {Path(path).name}: {exc!r}") from exc


def load(source: Path | bytes, *, map_location: Any = "cpu") -> dict:
    """Read a payload. Bytes are told by their content, a path by its suffix. Anything that is not
    safetensors goes to `torch.load(..., weights_only=True)`."""
    if isinstance(source, bytes):
        if _is_safetensors(source):
            return _from_bytes(source, map_location)
        source = io.BytesIO(source)
    elif Path(source).suffix == _SUFFIX:
        return _from_path(Path(source), map_location)
    import torch

    return torch.load(source, weights_only=True, map_location=map_location)


def _require_json(value: object, where: str) -> None:
    """Only what JSON gives back unchanged: no tuples, no non-string keys, no NaN, no tensors."""
    if value is None or isinstance(value, (str, int)):
        return
    if isinstance(value, float) and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            _require_json(item, where)
        return
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        for item in value.values():
            _require_json(item, where)
        return
    raise WeightsFileInvalid(f"{where}: {type(value).__name__} cannot be stored")


def _is_safetensors(data: bytes) -> bool:
    # safetensors: an 8-byte header length, then the JSON header. A torch zip and a legacy torch
    # pickle both have another byte at offset 8, so a damaged safetensors file stays one.
    return data[8:9] == b"{"


def _from_bytes(data: bytes, map_location: Any) -> dict:
    from safetensors import SafetensorError
    from safetensors.torch import load as load_bytes

    try:
        tensors = load_bytes(data)
    except SafetensorError as exc:
        raise WeightsFileInvalid(f"not a safetensors file: {exc}") from exc
    # valid from here on; `load_bytes` does not give the metadata back
    header = json.loads(data[8 : 8 + int.from_bytes(data[:8], "little")])
    return _payload(tensors, header.get("__metadata__"), map_location)


def _from_path(path: Path, map_location: Any) -> dict:
    from safetensors import SafetensorError, safe_open

    try:
        # "pread": the tensors are in memory, not mapped from the file, as after `torch.load`
        with safe_open(path, framework="pt", backend="pread") as stream:
            metadata = stream.metadata()
            tensors = stream.get_tensors()
    except SafetensorError as exc:
        raise WeightsFileInvalid(f"{path.name} is not a safetensors file: {exc}") from exc
    return _payload(tensors, metadata, map_location)


def _payload(tensors: Mapping[str, Any], metadata: Any, map_location: Any) -> dict:
    text = (metadata or {}).get(_PAYLOAD_KEY)
    if text is None:
        raise WeightsFileInvalid(f"the file has no {_PAYLOAD_KEY!r} metadata entry")
    try:
        out = json.loads(text)
    except json.JSONDecodeError as exc:
        raise WeightsFileInvalid(f"{_PAYLOAD_KEY!r} is not a JSON object: {exc}") from exc
    if not isinstance(out, dict):
        raise WeightsFileInvalid(f"{_PAYLOAD_KEY!r} is not a JSON object")
    groups: dict[str, dict] = {}
    for key, tensor in tensors.items():
        group, separator, name = key.partition(_SEP)
        if not separator or _SEP in name or group in out:
            raise WeightsFileInvalid(f"stored tensor name {key!r} is not <group>{_SEP}<name>")
        groups.setdefault(group, {})[name] = tensor.to(map_location)
    flat = groups.pop("", {})
    if flat and (groups or out):
        raise WeightsFileInvalid("the file mixes a flat and a nested payload")
    return {**out, **groups, **flat}
