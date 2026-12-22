"""KAIST Multispectral Pedestrian Dataset loader (RGB / LWIR) with D3T protocol support.

Supports multiple real-world directory layouts automatically:
  1. Kaggle `adlteam/kaist-dataset` images (`setXX/VYYY/{visible,lwir}/IXXXXX.jpg`)
     paired with an external `--annotation-root` such as:
       - `suleimanq/kaist-annotations` (`annotations-xml-new/setXX/VYYY/IXXXXX.xml`)
       - Official AR-CNN / D3T KAIST-Paired `.txt` (`annotations/setXX/VYYY/{visible,lwir}/IXXXXX.txt`)
  2. Combined datasets (`yash073/kaist-cvpr15`, `rklalp/kaist-improved`, official KAIST CVPR15,
     or VOC-converted KAIST) where images and annotations live under one root.

Annotation parsing follows the D3T (CVPR 2024) KAIST protocol by default:
  - Single class: `person` (index 0)
  - Keeps `person` with `occlusion != 2` (drops heavily occluded `occ == 2`)
  - Maps `cyclist` -> `person`
  - Skips `people` and `person?`
  - Auto-detects both KAIST XML `<x, y, w, h>` and VOC XML `<xmin, ymin, xmax, ymax>`,
    as well as KAIST `% bbGt version=3` `.txt` format.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

from PIL import Image
import torch
from torch.utils.data import Dataset

from configs.data import DataConfig
from data.augmentations import default_ir_transform, default_rgb_transform
from data.ir_annotations import IRAnnotation
from data.kaist_splits import load_kaist_split, normalize_kaist_stem


KAIST_CLASSES: List[str] = ["person"]
KAIST_CLASS_TO_IDX: Dict[str, int] = {"person": 0}
KAIST_NUM_CLASSES: int = len(KAIST_CLASSES)  # 1

_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
_MODALITY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "visible": ("visible", "rgb"),
    "lwir": ("lwir", "thermal"),
}


def _split_kaist_stem(stem: str) -> Tuple[str, str, str]:
    canonical = normalize_kaist_stem(stem)
    set_id, video_id, frame_id = canonical.split("/")
    return set_id, video_id, frame_id


def _image_candidates(root: Path, stem: str, modality: str) -> List[Path]:
    set_id, video_id, frame_id = _split_kaist_stem(stem)
    flat = f"{set_id}_{video_id}_{frame_id}"
    aliases = _MODALITY_ALIASES[modality]
    candidates: List[Path] = []
    for prefix in (
        root,
        root / "images",
        root / "kaist-cvpr15" / "images",
        root / "improved-kaist" / "images",
    ):
        for mod_dir in aliases:
            for ext in _IMAGE_EXTENSIONS:
                candidates.append(prefix / set_id / video_id / mod_dir / f"{frame_id}{ext}")
    for mod_dir in aliases:
        for ext in _IMAGE_EXTENSIONS:
            candidates.append(root / "JPEGImages" / f"{flat}_{mod_dir}{ext}")
    for ext in _IMAGE_EXTENSIONS:
        candidates.append(root / "JPEGImages" / f"{flat}{ext}")
    return candidates


def _annotation_search_roots(ann_root: Path) -> List[Path]:
    """Include immediate wrapper subfolders (e.g., unzipped Drive archives on Kaggle)."""
    roots = [ann_root]
    if ann_root.is_dir():
        try:
            children = sorted(
                child
                for child in ann_root.iterdir()
                if child.is_dir()
                and not child.name.startswith(".")
                and not child.name.startswith("set")
            )
        except OSError:
            children = []
        for child in children:
            if child not in roots:
                roots.append(child)
    return roots


def _annotation_candidates(ann_root: Path, stem: str, modality: str) -> List[Path]:
    set_id, video_id, frame_id = _split_kaist_stem(stem)
    flat = f"{set_id}_{video_id}_{frame_id}"
    aliases = _MODALITY_ALIASES[modality]
    candidates: List[Path] = []
    roots = _annotation_search_roots(ann_root)

    # 1. Modality-specific KAIST-Paired .txt (AR-CNN / D3T official layout)
    for base in roots:
        for prefix in (
            base,
            base / "annotations",
            base / "annotations-paired",
            base / "annotations_paired",
            base / "kaist-paired" / "annotations",
        ):
            for mod_dir in aliases:
                candidates.append(prefix / set_id / video_id / mod_dir / f"{frame_id}.txt")

    # 2. KAIST XML directories (suleimanq/kaist-annotations, yash073/kaist-cvpr15, etc.)
    for base in roots:
        for prefix in (
            base,
            base / "annotations-xml-new-sanitized",
            base / "annotations-xml-new",
            base / "annotations-xml",
            base / "Annotations",
        ):
            candidates.append(prefix / set_id / video_id / f"{frame_id}.xml")

    # 3. Shared KAIST .txt directories
    for base in roots:
        for prefix in (base, base / "annotations"):
            candidates.append(prefix / set_id / video_id / f"{frame_id}.txt")

    # 4. Flat VOC / improved-kaist layouts
    for base in roots:
        for mod_dir in aliases:
            candidates.append(base / "Annotations" / f"{flat}_{mod_dir}.xml")
        candidates.append(base / "Annotations" / f"{flat}.xml")
        for prefix in (
            base / "annotations" / "train",
            base / "annotations" / "test",
            base / "train" / "annotations",
            base / "test" / "annotations",
            base,
        ):
            candidates.append(prefix / f"{flat}.xml")
            candidates.append(prefix / f"{flat}.txt")

    # Deduplicate while preserving priority order.
    deduped: List[Path] = []
    seen = set()
    for path in candidates:
        if path not in seen:
            seen.add(path)
            deduped.append(path)
    return deduped


class _CachedPathResolver:
    """Resolve KAIST paths quickly by caching the first matching candidate slot."""

    def __init__(self, builder: Callable[[str], List[Path]]) -> None:
        self._builder = builder
        self._preferred_index: Optional[int] = None

    def resolve(self, stem: str) -> Optional[Path]:
        candidates = self._builder(stem)
        if self._preferred_index is not None and self._preferred_index < len(candidates):
            preferred = candidates[self._preferred_index]
            if preferred.is_file():
                return preferred
        for index, path in enumerate(candidates):
            if path.is_file():
                self._preferred_index = index
                return path
        return None


def resolve_kaist_image_path(root: Path | str, stem: str, modality: str) -> Optional[Path]:
    """Find the RGB (`visible`) or thermal (`lwir`) image for one KAIST stem."""
    if modality not in _MODALITY_ALIASES:
        raise ValueError(f"Unsupported KAIST modality {modality!r}; expected 'visible' or 'lwir'")
    base = Path(root)
    for candidate in _image_candidates(base, stem, modality):
        if candidate.is_file():
            return candidate
    return None


def resolve_kaist_annotation_path(
    annotation_root: Path | str, stem: str, modality: str
) -> Optional[Path]:
    """Find the `.txt` or `.xml` annotation file for one KAIST stem."""
    if modality not in _MODALITY_ALIASES:
        raise ValueError(f"Unsupported KAIST modality {modality!r}; expected 'visible' or 'lwir'")
    base = Path(annotation_root)
    for candidate in _annotation_candidates(base, stem, modality):
        if candidate.is_file():
            return candidate
    return None


def parse_kaist_txt(
    txt_path: Path,
    *,
    include_cyclist: bool = True,
    ignore_heavy_occlusion: bool = True,
    strict: bool = False,
) -> List[Dict]:
    """Parse a KAIST `% bbGt version=3` `.txt` annotation file into XYXY object dicts."""
    try:
        lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        if strict:
            raise
        return []

    objects: List[Dict] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        parts = line.split()
        if len(parts) < 5:
            if strict:
                raise ValueError(f"Malformed KAIST txt annotation line: {raw_line!r}")
            continue
        label = parts[0].strip().lower()
        try:
            occ = int(float(parts[5])) if len(parts) > 5 else 0
            x = float(parts[1])
            y = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
        except ValueError:
            if strict:
                raise
            continue

        if label == "person":
            if ignore_heavy_occlusion and occ == 2:
                continue
        elif label == "cyclist" and include_cyclist:
            label = "person"
        else:
            continue

        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0.0 or h <= 0.0:
            if strict:
                raise ValueError(f"Invalid KAIST txt box dimensions in {txt_path}")
            continue

        # Matches D3T/AR-CNN 1-based bbGt conversion while clamping negative origins.
        x1 = max(0.0, x - 1.0)
        y1 = max(0.0, y - 1.0)
        x2 = x1 + w
        y2 = y1 + h
        if x2 > x1 and y2 > y1:
            objects.append({"label": label, "box": [x1, y1, x2, y2]})
    return objects


def parse_kaist_xml(
    xml_path: Path,
    *,
    include_cyclist: bool = True,
    ignore_heavy_occlusion: bool = True,
    expected_size: Optional[Tuple[int, int]] = None,
    strict: bool = False,
) -> List[Dict]:
    """Parse KAIST XML (`<x,y,w,h>` or VOC `<xmin,ymin,xmax,ymax>`) into XYXY object dicts."""
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError):
        if strict:
            raise
        return []

    if root.tag.lower() != "annotation":
        if strict:
            raise ValueError("expected KAIST/VOC <annotation> root")
        return []

    if expected_size is not None:
        size = root.find("size")
        if size is not None:
            height_text = size.findtext("height")
            width_text = size.findtext("width")
            if height_text is not None and width_text is not None:
                height, width = expected_size
                if int(float(height_text)) != height or int(float(width_text)) != width:
                    if strict:
                        raise ValueError("annotation and IR image sizes differ")

    objects: List[Dict] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        occ_text = obj.findtext("occlusion")
        try:
            occ = int(float(occ_text)) if occ_text is not None and occ_text.strip() else 0
        except ValueError:
            if strict:
                raise
            occ = 0

        if name == "person":
            if ignore_heavy_occlusion and occ == 2:
                continue
        elif name == "cyclist" and include_cyclist:
            name = "person"
        else:
            continue

        bnd = obj.find("bndbox")
        if bnd is None:
            if strict:
                raise ValueError("missing <bndbox> in annotation object")
            continue

        try:
            if bnd.find("xmin") is not None and bnd.find("xmax") is not None:
                x1 = float(bnd.findtext("xmin"))
                y1 = float(bnd.findtext("ymin"))
                x2 = float(bnd.findtext("xmax"))
                y2 = float(bnd.findtext("ymax"))
            elif bnd.find("x") is not None and bnd.find("w") is not None:
                x = float(bnd.findtext("x"))
                y = float(bnd.findtext("y"))
                w = float(bnd.findtext("w"))
                h = float(bnd.findtext("h"))
                if w <= 0.0 or h <= 0.0:
                    if strict:
                        raise ValueError("non-positive KAIST XML box width/height")
                    continue
                x1, y1, x2, y2 = x, y, x + w, y + h
            else:
                if strict:
                    raise ValueError("unsupported <bndbox> coordinate schema")
                continue
        except (TypeError, ValueError):
            if strict:
                raise
            continue

        coords = (x1, y1, x2, y2)
        if not all(math.isfinite(v) for v in coords) or x2 <= x1 or y2 <= y1:
            if strict:
                raise ValueError("invalid annotation box coordinates")
            continue
        objects.append({"label": name, "box": [x1, y1, x2, y2]})
    return objects


def parse_kaist_annotation(
    ann_path: Path,
    *,
    include_cyclist: bool = True,
    ignore_heavy_occlusion: bool = True,
    expected_size: Optional[Tuple[int, int]] = None,
    strict: bool = False,
) -> List[Dict]:
    """Dispatch KAIST annotation parsing by file extension (`.xml` or `.txt`)."""
    suffix = ann_path.suffix.lower()
    if suffix == ".xml":
        return parse_kaist_xml(
            ann_path,
            include_cyclist=include_cyclist,
            ignore_heavy_occlusion=ignore_heavy_occlusion,
            expected_size=expected_size,
            strict=strict,
        )
    if suffix == ".txt":
        return parse_kaist_txt(
            ann_path,
            include_cyclist=include_cyclist,
            ignore_heavy_occlusion=ignore_heavy_occlusion,
            strict=strict,
        )
    if strict:
        raise ValueError(f"Unsupported KAIST annotation format: {ann_path}")
    return []


def kaist_objects_to_tensors(
    objects: Sequence[Dict],
    min_area: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert parsed KAIST objects to `(boxes [N, 4], labels [N])` tensors."""
    boxes: List[List[float]] = []
    labels: List[int] = []
    for obj in objects:
        x1, y1, x2, y2 = obj["box"]
        if (x2 - x1) * (y2 - y1) < min_area:
            continue
        label = obj["label"]
        if label not in KAIST_CLASS_TO_IDX:
            continue
        boxes.append([x1, y1, x2, y2])
        labels.append(KAIST_CLASS_TO_IDX[label])

    if boxes:
        return (
            torch.as_tensor(boxes, dtype=torch.float32),
            torch.as_tensor(labels, dtype=torch.int64),
        )
    return (
        torch.zeros((0, 4), dtype=torch.float32),
        torch.zeros((0,), dtype=torch.int64),
    )


class KAISTRGBDataset(Dataset):
    """Labeled KAIST visible (RGB) source domain."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        min_area: float = DataConfig.rgb_min_area,
        *,
        stems: Optional[Sequence[str]] = None,
        annotation_root: Optional[str] = None,
        split_dir: Optional[str] = None,
        include_cyclist: bool = True,
        ignore_heavy_occlusion: bool = True,
        nonempty_only: bool = False,
    ) -> None:
        self.root = Path(root)
        self.annotation_root = Path(annotation_root) if annotation_root is not None else self.root
        self.transform = transform or default_rgb_transform()
        self.min_area = float(min_area)
        self.include_cyclist = bool(include_cyclist)
        self.ignore_heavy_occlusion = bool(ignore_heavy_occlusion)
        self.nonempty_only = bool(nonempty_only)

        if stems is None:
            raw_stems = load_kaist_split(
                split,
                split_dir=split_dir,
                annotation_root=str(self.annotation_root),
                data_root=str(self.root),
            )
        else:
            raw_stems = [normalize_kaist_stem(s) for s in stems]

        img_resolver = _CachedPathResolver(lambda s: _image_candidates(self.root, s, "visible"))
        ann_resolver = _CachedPathResolver(
            lambda s: _annotation_candidates(self.annotation_root, s, "visible")
        )

        self.stems: List[str] = []
        self.image_paths: List[Path] = []
        self.annotation_paths: Dict[str, Optional[Path]] = {}
        for stem in raw_stems:
            img_path = img_resolver.resolve(stem)
            if img_path is None:
                continue
            ann_path = ann_resolver.resolve(stem)
            if self.nonempty_only:
                if ann_path is None:
                    continue
                objects = parse_kaist_annotation(
                    ann_path,
                    include_cyclist=self.include_cyclist,
                    ignore_heavy_occlusion=self.ignore_heavy_occlusion,
                )
                boxes, _ = kaist_objects_to_tensors(objects, self.min_area)
                if len(boxes) == 0:
                    continue
            self.stems.append(stem)
            self.image_paths.append(img_path)
            self.annotation_paths[stem] = ann_path

    def parse_objects_for_stem(self, stem: str) -> List[Dict]:
        ann_path = self.annotation_paths.get(stem)
        if ann_path is None or not ann_path.is_file():
            return []
        return parse_kaist_annotation(
            ann_path,
            include_cyclist=self.include_cyclist,
            ignore_heavy_occlusion=self.ignore_heavy_occlusion,
        )

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict, str]:
        stem = self.stems[idx]
        img_path = self.image_paths[idx]
        ann_path = self.annotation_paths.get(stem)
        if ann_path is None or not ann_path.is_file():
            raise FileNotFoundError(
                f"Missing KAIST annotation for RGB stem {stem!r} under {self.annotation_root}"
            )

        img = Image.open(img_path).convert("RGB")
        img_t = self.transform(img)

        objects = parse_kaist_annotation(
            ann_path,
            include_cyclist=self.include_cyclist,
            ignore_heavy_occlusion=self.ignore_heavy_occlusion,
        )
        boxes, labels = kaist_objects_to_tensors(objects, self.min_area)

        target = {"boxes": boxes, "labels": labels, "stem": stem}
        return img_t, target, stem


class KAISTIRDataset(Dataset):
    """Unlabeled KAIST thermal (LWIR) target domain — never reads annotations."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        *,
        stems: Optional[Sequence[str]] = None,
        annotation_root: Optional[str] = None,
        split_dir: Optional[str] = None,
    ) -> None:
        self.root = Path(root)
        self.transform = transform or default_ir_transform()

        if stems is None:
            raw_stems = load_kaist_split(
                split,
                split_dir=split_dir,
                annotation_root=annotation_root,
                data_root=str(self.root),
            )
        else:
            raw_stems = [normalize_kaist_stem(s) for s in stems]

        img_resolver = _CachedPathResolver(lambda s: _image_candidates(self.root, s, "lwir"))
        self.ir_paths: List[Path] = []
        self.sample_ids: List[str] = []
        for stem in raw_stems:
            img_path = img_resolver.resolve(stem)
            if img_path is not None:
                self.ir_paths.append(img_path)
                self.sample_ids.append(stem)

    def __len__(self) -> int:
        return len(self.ir_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        img = Image.open(self.ir_paths[idx])
        img_t = self.transform(img)
        return img_t, self.sample_ids[idx]


class KAISTIRValDataset(Dataset):
    """Labeled KAIST thermal (LWIR) evaluation dataset.

    Defaults to `nonempty_only=True` to match the D3T CVPR 2024 KAIST evaluation
    protocol (removing label-free test images: 2,252 -> ~1,216 frames).
    """

    def __init__(
        self,
        root: str,
        split: str = "validation",
        transform: Optional[Callable] = None,
        min_area: float = DataConfig.ir_val_min_area,
        *,
        stems: Optional[Sequence[str]] = None,
        annotation_root: Optional[str] = None,
        split_dir: Optional[str] = None,
        include_cyclist: bool = True,
        ignore_heavy_occlusion: bool = True,
        nonempty_only: bool = True,
    ) -> None:
        self.root = Path(root)
        self.annotation_root = Path(annotation_root) if annotation_root is not None else self.root
        self.transform = transform or default_ir_transform()
        self.min_area = float(min_area)
        self.include_cyclist = bool(include_cyclist)
        self.ignore_heavy_occlusion = bool(ignore_heavy_occlusion)
        self.nonempty_only = bool(nonempty_only)

        if stems is None:
            raw_stems = load_kaist_split(
                split,
                split_dir=split_dir,
                annotation_root=str(self.annotation_root),
                data_root=str(self.root),
            )
        else:
            raw_stems = [normalize_kaist_stem(s) for s in stems]

        img_resolver = _CachedPathResolver(lambda s: _image_candidates(self.root, s, "lwir"))
        ann_resolver = _CachedPathResolver(
            lambda s: _annotation_candidates(self.annotation_root, s, "lwir")
        )

        self.stems: List[str] = []
        self.image_paths: List[Path] = []
        self.annotation_paths: Dict[str, Path] = {}
        for stem in raw_stems:
            img_path = img_resolver.resolve(stem)
            ann_path = ann_resolver.resolve(stem)
            if img_path is None or ann_path is None:
                continue
            if self.nonempty_only:
                objects = parse_kaist_annotation(
                    ann_path,
                    include_cyclist=self.include_cyclist,
                    ignore_heavy_occlusion=self.ignore_heavy_occlusion,
                )
                boxes, _ = kaist_objects_to_tensors(objects, self.min_area)
                if len(boxes) == 0:
                    continue
            self.stems.append(stem)
            self.image_paths.append(img_path)
            self.annotation_paths[stem] = ann_path

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict, str]:
        stem = self.stems[idx]
        img_path = self.image_paths[idx]
        ann_path = self.annotation_paths[stem]

        img = Image.open(img_path)
        img_t = self.transform(img)

        objects = parse_kaist_annotation(
            ann_path,
            include_cyclist=self.include_cyclist,
            ignore_heavy_occlusion=self.ignore_heavy_occlusion,
        )
        boxes, labels = kaist_objects_to_tensors(objects, self.min_area)

        target = {"boxes": boxes, "labels": labels, "stem": stem}
        return img_t, target, stem


class KAISTIRAnnotationReader:
    """Audit-only KAIST IR label reader for pseudo-label diagnostics."""

    def __init__(
        self,
        data_root,
        *,
        annotation_root: Optional[str] = None,
        include_cyclist: bool = True,
        ignore_heavy_occlusion: bool = True,
    ) -> None:
        self.root = Path(data_root)
        self.annotation_root = Path(annotation_root) if annotation_root is not None else self.root
        self.include_cyclist = bool(include_cyclist)
        self.ignore_heavy_occlusion = bool(ignore_heavy_occlusion)
        self._resolver = _CachedPathResolver(
            lambda s: _annotation_candidates(self.annotation_root, s, "lwir")
        )

    def read(self, sample_ids, image_sizes, *, hflipped: bool):
        if len(sample_ids) != len(image_sizes):
            raise ValueError("IR annotation IDs and image sizes must align")
        return tuple(
            self._read_one(stem, size, hflipped)
            for stem, size in zip(sample_ids, image_sizes)
        )

    def _read_one(self, stem, image_size, hflipped) -> IRAnnotation:
        if not isinstance(stem, str) or not stem.strip():
            raise ValueError("KAIST IR annotation ID must be a non-empty stem")
        try:
            canonical = normalize_kaist_stem(stem)
        except ValueError:
            return IRAnnotation("invalid")

        path = self._resolver.resolve(canonical)
        if path is None:
            return IRAnnotation("missing")

        height, width = image_size
        try:
            objects = parse_kaist_annotation(
                path,
                include_cyclist=self.include_cyclist,
                ignore_heavy_occlusion=self.ignore_heavy_occlusion,
                expected_size=(height, width),
                strict=True,
            )
        except FileNotFoundError:
            return IRAnnotation("missing")
        except (ET.ParseError, OSError, TypeError, ValueError, AttributeError):
            return IRAnnotation("invalid")

        boxes, labels = kaist_objects_to_tensors(objects, min_area=0.0)
        if hflipped and len(boxes) > 0:
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        return IRAnnotation("available", {"boxes": boxes, "labels": labels, "stem": canonical})


__all__ = [
    "KAIST_CLASSES",
    "KAIST_CLASS_TO_IDX",
    "KAIST_NUM_CLASSES",
    "resolve_kaist_image_path",
    "resolve_kaist_annotation_path",
    "parse_kaist_txt",
    "parse_kaist_xml",
    "parse_kaist_annotation",
    "kaist_objects_to_tensors",
    "KAISTRGBDataset",
    "KAISTIRDataset",
    "KAISTIRValDataset",
    "KAISTIRAnnotationReader",
]
