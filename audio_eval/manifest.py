from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvalItem:
    id: str
    modality: str
    reference: str | None
    baseline: str
    candidate: str


@dataclass(frozen=True)
class EvalManifest:
    suite: str
    items: list[EvalItem]
    thresholds: dict[str, float] = field(default_factory=dict)


def load_manifest(path: str | Path) -> EvalManifest:
    manifest_path = Path(path)
    data: dict[str, Any] = json.loads(manifest_path.read_text())
    items = [
        EvalItem(
            id=str(item["id"]),
            modality=str(item.get("modality", "audio")),
            reference=item.get("reference"),
            baseline=str(item["baseline"]),
            candidate=str(item["candidate"]),
        )
        for item in data.get("items", [])
    ]
    if not items:
        raise ValueError("Manifest must include at least one item")
    return EvalManifest(
        suite=str(data.get("suite", manifest_path.stem)),
        items=items,
        thresholds={key: float(value) for key, value in data.get("thresholds", {}).items()},
    )
