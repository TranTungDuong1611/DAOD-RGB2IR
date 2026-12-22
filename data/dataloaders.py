import math
from pathlib import Path
from typing import Dict, List, Tuple
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from utils.helper import read_split_file

from .datasets import (
    FLIRRGBDataset,
    FLIRIRDataset,
    FLIRIRValDataset,
    _resolve_split_file,
)
from .kaist import (
    KAISTIRDataset,
    KAISTIRValDataset,
    KAISTRGBDataset,
)
from .kaist_splits import disjoint_kaist_train_stems
from .preprocessing import parse_voc_xml


# ---------------------------------------------------------------------------
# Collate functions
# ---------------------------------------------------------------------------

def detection_collate(batch: List) -> Tuple[torch.Tensor, List[Dict], Tuple[str, ...]]:
    return (
        torch.stack([b[0] for b in batch]),
        [b[1] for b in batch],
        tuple(b[2] for b in batch),
    )


def ir_collate(batch: List) -> Tuple[torch.Tensor, Tuple[str, ...]]:
    return torch.stack([b[0] for b in batch]), tuple(b[1] for b in batch)


def _disjoint_train_stems(root):
    """Partition the FLIR manifest before modality-specific missing-file filtering."""

    stems = read_split_file(_resolve_split_file(Path(root), "train"))
    if len(stems) < 2:
        raise ValueError("disjoint training requires at least two image IDs in align_train.txt")
    if len(set(stems)) != len(stems):
        raise ValueError("align_train.txt contains duplicate image IDs; disjoint training requires unique IDs")
    midpoint = len(stems) // 2
    return stems[:midpoint], stems[midpoint:]


def disjoint_train_stems(data_config) -> Tuple[List[str], List[str]]:
    """Partition source/target training stems according to the configured dataset."""
    dataset_name = getattr(data_config, "dataset", "flir")
    if dataset_name == "kaist":
        return disjoint_kaist_train_stems(
            data_config.root,
            annotation_root=getattr(data_config, "annotation_root", None),
            split_dir=getattr(data_config, "split_dir", None),
        )
    return _disjoint_train_stems(data_config.root)


def compute_repeat_factors(dataset, threshold: float) -> torch.Tensor:
    """Compute LVIS-style per-image repeat factors for labeled source sampling."""
    if isinstance(threshold, bool) or not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("repeat factor threshold must be finite and non-negative")
    num_images = len(dataset)
    if num_images == 0:
        return torch.zeros(0, dtype=torch.double)
    if threshold == 0.0:
        return torch.ones(num_images, dtype=torch.double)

    image_categories: List[set[str]] = []
    category_counts: Dict[str, int] = {}
    min_area = float(dataset.min_area)
    use_dataset_parser = hasattr(dataset, "parse_objects_for_stem")
    for stem in dataset.stems:
        present: set[str] = set()
        if use_dataset_parser:
            objects = dataset.parse_objects_for_stem(stem)
        else:
            ann_path = dataset.root / "Annotations" / f"{stem}.xml"
            objects = parse_voc_xml(ann_path) if ann_path.is_file() else []
        for obj in objects:
            x1, y1, x2, y2 = obj["box"]
            if (x2 - x1) * (y2 - y1) >= min_area:
                present.add(obj["label"])
        image_categories.append(present)
        for label in present:
            category_counts[label] = category_counts.get(label, 0) + 1

    category_factors = {
        label: max(1.0, math.sqrt(threshold / (count / num_images)))
        for label, count in category_counts.items()
        if count > 0
    }
    factors = [
        max((category_factors[label] for label in present), default=1.0)
        for present in image_categories
    ]
    return torch.tensor(factors, dtype=torch.double)


def build_loader(
    dataset, settings, *, collate_fn, device, shuffle, drop_last, generator=None, sampler=None
):
    """Create train, validation and audit loaders with the same runtime settings."""
    return DataLoader(
        dataset, batch_size=settings.batch_size, num_workers=settings.num_workers,
        shuffle=False if sampler is not None else shuffle,
        sampler=sampler, drop_last=drop_last, collate_fn=collate_fn,
        pin_memory=torch.device(device).type == "cuda", generator=generator,
    )


def _make_rgb_dataset(data_config, *, split: str, stems=None, nonempty_only: bool = False):
    dataset_name = getattr(data_config, "dataset", "flir")
    if dataset_name == "kaist":
        return KAISTRGBDataset(
            data_config.root,
            split=split,
            stems=stems,
            min_area=data_config.rgb_min_area,
            annotation_root=data_config.annotation_root,
            split_dir=data_config.split_dir,
            include_cyclist=data_config.kaist_include_cyclist,
            ignore_heavy_occlusion=data_config.kaist_ignore_heavy_occlusion,
            nonempty_only=nonempty_only,
        )
    return FLIRRGBDataset(
        data_config.root, split=split, stems=stems, min_area=data_config.rgb_min_area
    )


def _make_ir_train_dataset(data_config, *, split: str = "train", stems=None):
    dataset_name = getattr(data_config, "dataset", "flir")
    if dataset_name == "kaist":
        return KAISTIRDataset(
            data_config.root,
            split=split,
            stems=stems,
            annotation_root=data_config.annotation_root,
            split_dir=data_config.split_dir,
        )
    return FLIRIRDataset(data_config.root, split=split, stems=stems)


def _make_ir_val_dataset(data_config, *, split: str = "validation"):
    dataset_name = getattr(data_config, "dataset", "flir")
    if dataset_name == "kaist":
        return KAISTIRValDataset(
            data_config.root,
            split=split,
            min_area=data_config.ir_val_min_area,
            annotation_root=data_config.annotation_root,
            split_dir=data_config.split_dir,
            include_cyclist=data_config.kaist_include_cyclist,
            ignore_heavy_occlusion=data_config.kaist_ignore_heavy_occlusion,
            nonempty_only=data_config.kaist_eval_nonempty_only,
        )
    return FLIRIRValDataset(
        data_config.root, split=split, min_area=data_config.ir_val_min_area
    )


def build_rgb_train_dataloader(config, *, stems=None):
    if stems is None:
        stems, _ = disjoint_train_stems(config.data)
    dataset = _make_rgb_dataset(config.data, split="train", stems=stems)
    settings = config.loader.train
    sampler = None
    if settings.shuffle and config.data.rgb_rfs_threshold > 0.0 and len(dataset) > 0:
        repeat_factors = compute_repeat_factors(dataset, config.data.rgb_rfs_threshold)
        if bool((repeat_factors > 1.0).any()):
            sampler = WeightedRandomSampler(
                weights=repeat_factors,
                num_samples=len(dataset),
                replacement=True,
            )
    return build_loader(
        dataset, settings, collate_fn=detection_collate, device=config.device,
        shuffle=settings.shuffle, drop_last=settings.drop_last, sampler=sampler,
    )


def build_ir_train_dataloader(config, *, stems=None):
    if stems is None:
        _, stems = disjoint_train_stems(config.data)
    dataset = _make_ir_train_dataset(config.data, split="train", stems=stems)
    settings = config.loader.train
    return build_loader(dataset, settings, collate_fn=ir_collate, device=config.device,
                        shuffle=settings.shuffle, drop_last=settings.drop_last)


def build_rgb_val_dataloader(config):
    nonempty = (
        config.data.kaist_eval_nonempty_only
        if getattr(config.data, "dataset", "flir") == "kaist"
        else False
    )
    dataset = _make_rgb_dataset(config.data, split="validation", nonempty_only=nonempty)
    settings = config.loader.eval
    return build_loader(dataset, settings, collate_fn=detection_collate, device=config.device,
                        shuffle=settings.shuffle, drop_last=False,
                        generator=torch.Generator().manual_seed(settings.seed))


def build_ir_val_dataloader(config):
    dataset = _make_ir_val_dataset(config.data, split="validation")
    settings = config.loader.eval
    return build_loader(dataset, settings, collate_fn=detection_collate, device=config.device,
                        shuffle=settings.shuffle, drop_last=False,
                        generator=torch.Generator().manual_seed(settings.seed))


def build_dataloaders(config) -> Dict[str, DataLoader]:
    source_stems, target_stems = disjoint_train_stems(config.data)
    return {
        "rgb_train": build_rgb_train_dataloader(config, stems=source_stems),
        "ir_train": build_ir_train_dataloader(config, stems=target_stems),
        "rgb_val": build_rgb_val_dataloader(config),
        "ir_val": build_ir_val_dataloader(config),
    }
