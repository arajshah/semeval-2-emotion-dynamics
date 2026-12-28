"""Serialize configuration objects deterministically and compute truncated SHA-256 digests.
Configuration hashes contain 16 hexadecimal characters.
"""
from __future__ import annotations

"""Stable hashing helpers for run configs and artifacts.

Serializes objects to canonical JSON so the same config always hashes to
the same value, and hashes configs and files for provenance records.
"""

import hashlib
import json
from typing import Any


def stable_json_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config_hash(config: dict) -> str:
    encoded = stable_json_dumps(config).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]
