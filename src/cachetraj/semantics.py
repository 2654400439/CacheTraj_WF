from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd


def anonymized_resource_type(url: str, mime_type: str = "") -> str:
    path = urlparse(url).path.lower()
    mime = (mime_type or "").lower()
    if "javascript" in mime or path.endswith(".js"):
        return "script"
    if "css" in mime or path.endswith(".css"):
        return "style"
    if "image" in mime or path.endswith((".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")):
        return "image"
    if "font" in mime or path.endswith((".woff", ".woff2", ".ttf", ".otf")):
        return "font"
    if "json" in mime or path.endswith(".json"):
        return "json"
    if "html" in mime:
        return "document"
    return "other"


def stable_anonymous_id(value: str, prefix: str = "site") -> str:
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def cache_outcome(row: pd.Series) -> str:
    status = int(row.get("status", 0) or 0)
    if bool(row.get("fromDiskCache", False)) or bool(row.get("fromMemoryCache", False)):
        return "local_cache"
    if status == 304:
        return "validated_304"
    if status >= 200 and status < 300:
        return "network_2xx"
    return f"status_{status}"


def summarize_browser_log(log_csv: Path, sample_id: str, site_id: str | None = None) -> dict:
    """Summarize Chrome performance-log CSV without retaining domains or URLs."""
    events = []
    with log_csv.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        frame = pd.read_csv(handle)
    for _, row in frame.iterrows():
        raw = row.iloc[-1]
        try:
            event = json.loads(raw)
        except Exception:
            continue
        message = event.get("message", event)
        if message.get("method") != "Network.responseReceived":
            continue
        response = message.get("params", {}).get("response", {})
        if not response:
            continue
        events.append(response)

    resource_counts = Counter()
    outcome_counts = Counter()
    status_counts = Counter()
    byte_total = 0
    for response in events:
        rtype = anonymized_resource_type(response.get("url", ""), response.get("mimeType", ""))
        resource_counts[rtype] += 1
        row = pd.Series(response)
        outcome_counts[cache_outcome(row)] += 1
        status_counts[str(int(response.get("status", 0) or 0))] += 1
        byte_total += int(response.get("encodedDataLength", 0) or 0)

    summary = {
        "sample_id": sample_id,
        "site_id": site_id or "",
        "n_resources": int(len(events)),
        "encoded_bytes": int(byte_total),
        "resource_counts": dict(resource_counts),
        "cache_outcomes": dict(outcome_counts),
        "status_counts": dict(status_counts),
    }
    return summary


def serialize_summary(summary: dict) -> str:
    """Convert cache attributes into a compact text string for offline embeddings."""
    parts = [
        f"resources={summary.get('n_resources', 0)}",
        f"bytes={summary.get('encoded_bytes', 0)}",
    ]
    for name, values in [
        ("types", summary.get("resource_counts", {})),
        ("outcomes", summary.get("cache_outcomes", {})),
        ("status", summary.get("status_counts", {})),
    ]:
        items = ",".join(f"{k}:{v}" for k, v in sorted(values.items()))
        parts.append(f"{name}=[{items}]")
    return " ; ".join(parts)


def structured_vector(summary: dict, feature_names: list[str] | None = None):
    values = {
        "n_resources": float(summary.get("n_resources", 0)),
        "encoded_bytes_log": float(np.log1p(summary.get("encoded_bytes", 0))),
    }
    for prefix, mapping in [
        ("type", summary.get("resource_counts", {})),
        ("outcome", summary.get("cache_outcomes", {})),
        ("status", summary.get("status_counts", {})),
    ]:
        total = max(sum(mapping.values()), 1)
        for key, value in mapping.items():
            values[f"{prefix}:{key}"] = float(value) / total
    if feature_names is None:
        feature_names = sorted(values)
    return np.asarray([values.get(name, 0.0) for name in feature_names], dtype=np.float32), feature_names

