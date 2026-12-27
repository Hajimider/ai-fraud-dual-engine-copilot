"""Configuration and deterministic hashing helpers.

All paths are resolved relative to the project/working directory without hardcoding
machine-specific absolute paths, real credentials, or secrets.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_API_TOKENS: dict[str, dict[str, Any]] = {
    "dev-analyst-token": {"role": "analyst", "scopes": ["default", "high_risk"]},
    "dev-restricted-token": {"role": "viewer", "scopes": ["restricted_only"]},
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_code_digest(src_root: Path | None = None) -> str:
    root = src_root or Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_api_tokens() -> dict[str, dict[str, Any]]:
    raw = os.getenv("FRAUD_API_TOKENS_JSON")
    if not raw:
        return {k: dict(v) for k, v in DEFAULT_API_TOKENS.items()}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("FRAUD_API_TOKENS_JSON must be a JSON object")
    return parsed


@dataclass(frozen=True)
class Settings:
    database_url: str | None = None
    hash_secret: str = "dev-only-hmac-secret"
    artifacts_dir: Path = Path("artifacts")
    raw_data_dir: Path = Path("../fraud-risk-analysis/data/ieee")
    default_mode: str = "demo"
    online_llm_authorized: bool = False
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_model: str = "gpt-4o-mini"
    api_tokens: dict[str, dict[str, Any]] = field(default_factory=load_api_tokens)

    @classmethod
    def from_env(cls) -> Settings:
        project_root = Path(__file__).resolve().parents[2]
        try:
            from dotenv import load_dotenv

            load_dotenv(dotenv_path=project_root / ".env", override=False)
        except ImportError:
            pass
        return cls(
            database_url=os.getenv("FRAUD_DATABASE_URL") or None,
            hash_secret=os.getenv("FRAUD_HASH_SECRET", "dev-only-hmac-secret"),
            artifacts_dir=Path(os.getenv("FRAUD_ARTIFACTS_DIR", "artifacts")),
            raw_data_dir=Path(os.getenv("FRAUD_RAW_DATA_DIR", "../fraud-risk-analysis/data/ieee")),
            default_mode=os.getenv("FRAUD_DEFAULT_MODE", "demo"),
            online_llm_authorized=parse_bool_env("FRAUD_ONLINE_LLM_AUTHORIZED", False),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            api_tokens=load_api_tokens(),
        )
