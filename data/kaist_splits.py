"""KAIST split-file loading and D3T disjoint (unpaired) train partitioning.

Reads plain-text split manifests (e.g. ``splits/trainval.txt`` and
``splits/test.txt``) from ``--split-dir``, ``--annotation-root`` (such as an
unpacked ``kaist-paired.zip`` archive), or ``--data_root``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from utils.helper import read_split_file


def normalize_kaist_stem(raw_stem: str) -> str:
    """Normalize KAIST frame IDs to canonical ``setXX/VYYY/IXXXXX`` form."""
    text = raw_stem.strip().replace("\\", "/")
    for suffix in (".jpg", ".jpeg", ".png", ".xml", ".txt"):
        if text.lower().endswith(suffix):
            text = text[: -len(suffix)]
            break
    parts = [part for part in text.split("/") if part]
    if len(parts) == 4 and parts[2].lower() in {"visible", "lwir", "thermal"}:
        parts = [parts[0], parts[1], parts[3]]
    elif len(parts) == 1 and "_" in parts[0]:
        tokens = parts[0].split("_")
        if (
            len(tokens) >= 3
            and tokens[0].startswith("set")
            and tokens[1].startswith("V")
        ):
            parts = [tokens[0], tokens[1], tokens[2]]
    if len(parts) != 3:
        raise ValueError(
            f"Unsupported KAIST stem {raw_stem!r}; expected 'setXX/VYYY/IXXXXX' or 'setXX_VYYY_IXXXXX'"
        )
    return "/".join(parts)


def _split_search_dirs(root: Path, *, include_direct_root_first: bool = False) -> List[Path]:
    dirs: List[Path] = []
    if include_direct_root_first:
        dirs.append(root)
    dirs.extend([
        root / "splits",
        root / "kaist-paired" / "splits",
        root / "ImageSets" / "Main",
        root / "imageSets",
    ])
    if root.is_dir():
        try:
            children = sorted(
                child
                for child in root.iterdir()
                if child.is_dir()
                and not child.name.startswith(".")
                and not child.name.startswith("set")
            )
        except OSError:
            children = []
        for child in children:
            dirs.append(child / "splits")
            dirs.append(child / "ImageSets" / "Main")
    if not include_direct_root_first:
        dirs.append(root)

    deduped: List[Path] = []
    seen = set()
    for directory in dirs:
        if directory not in seen:
            seen.add(directory)
            deduped.append(directory)
    return deduped


def resolve_kaist_split_file(
    split: str,
    *,
    split_dir: Optional[str] = None,
    annotation_root: Optional[str] = None,
    data_root: Optional[str] = None,
) -> Path:
    """Locate the plain-text KAIST split manifest on disk."""
    normalized = split.strip().lower()
    if normalized in {"train", "trainval"}:
        filenames = ("trainval.txt", "train.txt", "train-all-02.txt")
    elif normalized in {"validation", "val", "test"}:
        filenames = ("test.txt", "val.txt", "validation.txt", "test-all-20.txt")
    else:
        raise ValueError(
            f"Unsupported KAIST split {split!r}; expected 'train', 'trainval', 'validation', 'val', or 'test'"
        )

    search_dirs: List[Path] = []
    if split_dir is not None:
        search_dirs.extend(_split_search_dirs(Path(split_dir), include_direct_root_first=True))
    else:
        for base in (annotation_root, data_root):
            if base is not None:
                for directory in _split_search_dirs(Path(base)):
                    if directory not in search_dirs:
                        search_dirs.append(directory)

    for directory in search_dirs:
        for name in filenames:
            candidate = directory / name
            if candidate.is_file():
                return candidate

    checked_roots = [
        str(path)
        for path in (split_dir, annotation_root, data_root)
        if path is not None
    ]
    raise FileNotFoundError(
        f"KAIST split file for {split!r} ({', '.join(filenames)}) not found under "
        f"{checked_roots or ['<no root provided>']}; place splits/trainval.txt and "
        f"splits/test.txt inside --annotation-root, --data_root, or pass --split-dir"
    )


def load_kaist_split(
    split: str,
    *,
    split_dir: Optional[str] = None,
    annotation_root: Optional[str] = None,
    data_root: Optional[str] = None,
) -> List[str]:
    """Load and normalize KAIST stems from a split `.txt` file on disk."""
    split_file = resolve_kaist_split_file(
        split,
        split_dir=split_dir,
        annotation_root=annotation_root,
        data_root=data_root,
    )
    return [normalize_kaist_stem(line) for line in read_split_file(split_file)]


def disjoint_kaist_train_stems(
    data_root: Optional[str] = None,
    *,
    annotation_root: Optional[str] = None,
    split_dir: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """Partition KAIST train stems into disjoint RGB source and unlabeled IR target halves.

    Follows the D3T CVPR 2024 protocol: first half (4,446 stems) for labeled RGB
    source training, second half (4,446 stems) for unlabeled thermal target
    training, partitioned before missing-file filtering so domains never overlap.
    """
    stems = load_kaist_split(
        "train",
        split_dir=split_dir,
        annotation_root=annotation_root,
        data_root=data_root,
    )
    if len(stems) < 2:
        raise ValueError("disjoint KAIST training requires at least two image IDs")
    if len(set(stems)) != len(stems):
        raise ValueError("KAIST train split contains duplicate image IDs; disjoint training requires unique IDs")
    midpoint = len(stems) // 2
    return stems[:midpoint], stems[midpoint:]


__all__ = [
    "normalize_kaist_stem",
    "resolve_kaist_split_file",
    "load_kaist_split",
    "disjoint_kaist_train_stems",
]
