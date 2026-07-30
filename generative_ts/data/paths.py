from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from generative_ts.paths import DATASETS_ROOT, PROJECT_ROOT


def _dataset_name_variants(name: str) -> list[str]:
    variants = [
        name,
        name.replace("stdY1.0", "stdY1"),
        name.replace("_sigmaf1.0", ""),
        name.replace("_sigmaf1", ""),
        name.replace("_sigmaf1", "").replace("stdY1.0", "stdY1"),
    ]
    return list(dict.fromkeys(variants))


def resolve_dataset_dir(
    dataset_path: str | Path,
    *,
    family_hints: Iterable[str] = (),
    fuzzy: bool = True,
) -> Path:
    """Resolve a dataset directory from canonical and historical references."""

    raw = Path(dataset_path).expanduser()
    roots = [DATASETS_ROOT]
    roots.extend(DATASETS_ROOT / family for family in family_hints)

    candidates = [raw]
    if not raw.is_absolute():
        candidates.append(PROJECT_ROOT / raw)
    candidates.extend(root / variant for root in roots for variant in _dataset_name_variants(raw.name))
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()

    if fuzzy:
        for root in roots:
            if not root.is_dir():
                continue
            for variant in _dataset_name_variants(raw.name):
                matches = sorted(path for path in root.glob(f"{variant}*") if path.is_dir())
                if matches:
                    return matches[0].resolve()

    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"dataset directory not found: {dataset_path}; searched: {searched}")


__all__ = ["resolve_dataset_dir"]
