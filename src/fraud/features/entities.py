"""Type-specific entity normalization and HMAC-SHA256 keyed hashing.

Missing entities strictly return None and are never bucketed into a shared entity key.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import math
import re
from typing import Any

ENTITY_TYPES: tuple[str, ...] = ("card", "email", "device", "addr")

ENTITY_RAW_COLUMNS: dict[str, str] = {
    "card": "card1",
    "email": "P_emaildomain",
    "device": "DeviceInfo",
    "addr": "addr1",
}

_NULL_TOKENS = frozenset({"", "nan", "none", "null", "na", "n/a", "<na>"})
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_entity_value(entity_type: str, raw_value: Any) -> str | None:
    """Normalize a raw entity value by type. Returns None when missing/invalid."""
    if raw_value is None:
        return None
    if isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, float):
        if not math.isfinite(raw_value):
            return None
        if entity_type in ("card", "addr") and raw_value.is_integer():
            return str(int(raw_value))
        return f"{raw_value:.6g}"
    if isinstance(raw_value, int):
        return str(raw_value)

    text = str(raw_value).strip()
    if not text or text.lower() in _NULL_TOKENS:
        return None

    if entity_type in ("card", "addr"):
        # Canonicalize integer-like numeric strings such as "315.0" -> "315"
        try:
            num = float(text)
            if math.isfinite(num):
                return str(int(num)) if num.is_integer() else f"{num:.6g}"
        except ValueError:
            pass
        return text.lower()

    if entity_type == "email":
        cleaned = text.lower().rstrip(".")
        return cleaned if cleaned and cleaned not in _NULL_TOKENS else None

    if entity_type == "device":
        cleaned = _WHITESPACE_RE.sub(" ", text).strip().lower()
        return cleaned if cleaned and cleaned not in _NULL_TOKENS else None

    raise ValueError(f"Unsupported entity_type: {entity_type}")


class EntityHasher:
    """Cached HMAC-SHA256 keyed hasher for the 4 fraud entities."""

    def __init__(self, secret: str) -> None:
        if not secret:
            raise ValueError("EntityHasher requires a non-empty secret")
        self._secret_bytes = secret.encode("utf-8")
        self._caches: dict[str, dict[Any, str | None]] = {et: {} for et in ENTITY_TYPES}

    def hash_value(self, entity_type: str, raw_value: Any) -> str | None:
        cache = self._caches[entity_type]
        # Fast path for hashable values (handles float NaN carefully because NaN != NaN)
        if raw_value is None:
            return None
        if isinstance(raw_value, float) and math.isnan(raw_value):
            return None
        try:
            cached = cache.get(raw_value, _SENTINEL)
            if cached is not _SENTINEL:
                return cached  # type: ignore[return-value]
        except TypeError:
            pass

        norm = normalize_entity_value(entity_type, raw_value)
        if norm is None:
            result: str | None = None
        else:
            msg = f"{entity_type}:{norm}".encode()
            result = hmac.new(self._secret_bytes, msg, hashlib.sha256).hexdigest()[:32]

        with contextlib.suppress(TypeError):
            cache[raw_value] = result
        return result

    def hash_series(self, entity_type: str, values: list[Any]) -> list[str | None]:
        """Fast batch hashing for a Python list of raw entity values."""
        cache = self._caches[entity_type]
        secret = self._secret_bytes
        out: list[str | None] = [None] * len(values)
        is_numeric_type = entity_type in ("card", "addr")

        for i, v in enumerate(values):
            if v is None:
                continue
            if isinstance(v, float) and v != v:  # fast NaN check
                continue
            hit = cache.get(v, _SENTINEL)
            if hit is not _SENTINEL:
                out[i] = hit  # type: ignore[assignment]
                continue
            norm = normalize_entity_value(entity_type, v)
            if norm is None:
                cache[v] = None
            else:
                if is_numeric_type:
                    digest = hmac.new(secret, f"{entity_type}:{norm}".encode(), hashlib.sha256).hexdigest()[:32]
                else:
                    digest = hmac.new(secret, f"{entity_type}:{norm}".encode(), hashlib.sha256).hexdigest()[:32]
                cache[v] = digest
                out[i] = digest
        return out


_SENTINEL = object()
