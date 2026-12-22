"""Unit and integration tests for KAIST dataset, D3T unpaired protocol, training, and COCO eval."""

from __future__ import annotations

from dataclasses import asdict
import json
import logging
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch
from torchvision.models.detection import FCOS

from config import (
    ClassificationInitMode,
    DataConfig,
    FCOSModelConfig,
    PseudoLabelEvalConfig,
    TrainingConfig,
)
from data import (
    KAISTIRAnnotationReader,
    KAISTIRDataset,
    KAISTIRValDataset,
    build_dataloaders,
    disjoint_kaist_train_stems,
    load_kaist_split,
    normalize_kaist_stem,
)
from data.kaist import (
    parse_kaist_annotation,
    parse_kaist_txt,
    parse_kaist_xml,
)
import evaluate_coco
from evaluator import select_fixed_ir_subset
from example_flir import build_training_config, parse_args
from models.fcos_models import build_fcos_model
import notebook_support
from test_fcos_adapter import TinyBackbone
from training.bootstrap import build_training


def _write_kaist_images(root: Path, stems, *, modality_dir_layout: str = "adlteam"):
    """Write synthetic RGB (visible) and thermal (lwir) images for given KAIST stems."""
    for idx, stem in enumerate(stems):
        set_id, video_id, frame_id = stem.split("/")
        base = root if modality_dir_layout == "adlteam" else root / "images"
        vis_dir = base / set_id / video_id / "visible"
        ir_dir = base / set_id / video_id / "lwir"
        vis_dir.mkdir(parents=True, exist_ok=True)
        ir_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), color=(100 + idx % 50, 80, 60)).save(vis_dir / f"{frame_id}.jpg")
        Image.new("L", (64, 64), color=120 + idx % 50).save(ir_dir / f"{frame_id}.jpg")


def _write_kaist_paired_txt(ann_root: Path, stem: str, modality: str, lines: list[str], *, wrapper: str = "annotations"):
    set_id, video_id, frame_id = stem.split("/")
    target_dir = ann_root / wrapper / set_id / video_id / modality
    target_dir.mkdir(parents=True, exist_ok=True)
    content = "\n".join(["% bbGt version=3", *lines]) + "\n"
    (target_dir / f"{frame_id}.txt").write_text(content, encoding="utf-8")


def _write_kaist_xml(ann_root: Path, stem: str, objects_xml: str, *, folder: str = "annotations-xml-new"):
    set_id, video_id, frame_id = stem.split("/")
    target_dir = ann_root / folder / set_id / video_id
    target_dir.mkdir(parents=True, exist_ok=True)
    xml = (
        "<annotation>"
        "<size><width>64</width><height>64</height><depth>3</depth></size>"
        f"{objects_xml}"
        "</annotation>"
    )
    (target_dir / f"{frame_id}.xml").write_text(xml, encoding="utf-8")


class KAISTSplitProtocolTests(unittest.TestCase):
    def test_splits_are_read_from_annotation_root_archive_layout_without_split_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            ann_root = Path(tmp) / "kaist_paired_dataset"
            splits_dir = ann_root / "kaist-paired" / "splits"
            splits_dir.mkdir(parents=True)
            train_stems = [
                "set00/V000/I01217",
                "set02/V002/I00151",
                "set02/V002/I00153",
                "set05/V000/I02461",
            ]
            test_stems = [
                "set06/V000/I00019",
                "set11/V001/I01539",
            ]
            (splits_dir / "trainval.txt").write_text("\n".join(train_stems) + "\n", encoding="utf-8")
            (splits_dir / "test.txt").write_text("\n".join(test_stems) + "\n", encoding="utf-8")

            source, target = disjoint_kaist_train_stems(annotation_root=str(ann_root))
            self.assertEqual(source, train_stems[:2])
            self.assertEqual(target, train_stems[2:])
            self.assertTrue(set(source).isdisjoint(target))
            self.assertEqual(
                load_kaist_split("validation", annotation_root=str(ann_root)),
                test_stems,
            )

    def test_missing_split_file_raises_without_embedded_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "trainval.txt"):
                disjoint_kaist_train_stems(data_root=tmp, annotation_root=tmp)
            with self.assertRaisesRegex(FileNotFoundError, "test.txt"):
                load_kaist_split("validation", data_root=tmp, annotation_root=tmp)

    def test_normalize_kaist_stem_handles_common_variants(self):
        self.assertEqual(normalize_kaist_stem("set00/V000/I01217"), "set00/V000/I01217")
        self.assertEqual(normalize_kaist_stem("set00\\V000\\I01217.jpg"), "set00/V000/I01217")
        self.assertEqual(normalize_kaist_stem("set00/V000/visible/I01217.jpg"), "set00/V000/I01217")
        self.assertEqual(normalize_kaist_stem("set06/V001/lwir/I00019.txt"), "set06/V001/I00019")
        self.assertEqual(normalize_kaist_stem("set03_V000_I00073.xml"), "set03/V000/I00073")
        with self.assertRaises(ValueError):
            normalize_kaist_stem("invalid_stem")

    def test_custom_split_dir_overrides_bundled_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            split_dir = Path(tmp)
            stems = [
                "set00/V000/I00010",
                "set00/V000/I00020",
                "set03/V000/I00010",
                "set03/V000/I00020",
            ]
            (split_dir / "trainval.txt").write_text("\n".join(stems) + "\n", encoding="utf-8")
            src, tgt = disjoint_kaist_train_stems(split_dir=str(split_dir))
            self.assertEqual(src, stems[:2])
            self.assertEqual(tgt, stems[2:])

            (split_dir / "trainval.txt").write_text(
                "\n".join(stems[:3] + [stems[0]]) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                disjoint_kaist_train_stems(split_dir=str(split_dir))


class KAISTParserTests(unittest.TestCase):
    def test_parse_kaist_txt_follows_d3t_ar_cnn_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            txt = Path(tmp) / "I00001.txt"
            txt.write_text(
                "\n".join([
                    "% bbGt version=3",
                    "person 11 21 30 50 0 0 0 0 0 0 0",   # occ=0 -> keep: [10, 20, 40, 70]
                    "person 5 6 10 20 1 0 0 0 0 0 0",     # occ=1 -> keep: [4, 5, 14, 25]
                    "person 15 15 20 40 2 0 0 0 0 0 0",   # occ=2 -> skip by default
                    "cyclist 31 41 12 24 0 0 0 0 0 0 0",  # cyclist -> map to person
                    "people 1 1 50 50 0 0 0 0 0 0 0",     # people -> skip
                    "person? 2 2 20 20 0 0 0 0 0 0 0",    # person? -> skip
                ]) + "\n",
                encoding="utf-8",
            )
            objs = parse_kaist_txt(txt)
            self.assertEqual(len(objs), 3)
            self.assertEqual([o["label"] for o in objs], ["person", "person", "person"])
            self.assertEqual(objs[0]["box"], [10.0, 20.0, 40.0, 70.0])
            self.assertEqual(objs[1]["box"], [4.0, 5.0, 14.0, 25.0])
            self.assertEqual(objs[2]["box"], [30.0, 40.0, 42.0, 64.0])

            no_cyc = parse_kaist_txt(txt, include_cyclist=False)
            self.assertEqual(len(no_cyc), 2)

            keep_occ = parse_kaist_txt(txt, ignore_heavy_occlusion=False)
            self.assertEqual(len(keep_occ), 4)

    def test_parse_kaist_xml_handles_both_xywh_and_voc_xyxy_schemas(self):
        with tempfile.TemporaryDirectory() as tmp:
            xywh_path = Path(tmp) / "xywh.xml"
            xywh_path.write_text(
                """<annotation>
                <size><width>640</width><height>480</height><depth>3</depth></size>
                <object><name>person</name><occlusion>0</occlusion>
                  <bndbox><x>100</x><y>50</y><w>30</w><h>80</h></bndbox></object>
                <object><name>person</name><occlusion>2</occlusion>
                  <bndbox><x>10</x><y>10</y><w>20</w><h>40</h></bndbox></object>
                <object><name>cyclist</name><occlusion>0</occlusion>
                  <bndbox><x>200</x><y>60</y><w>25</w><h>70</h></bndbox></object>
                <object><name>people</name><occlusion>0</occlusion>
                  <bndbox><x>300</x><y>60</y><w>50</w><h>70</h></bndbox></object>
                </annotation>""",
                encoding="utf-8",
            )
            objs = parse_kaist_xml(xywh_path)
            self.assertEqual(len(objs), 2)
            self.assertEqual(objs[0], {"label": "person", "box": [100.0, 50.0, 130.0, 130.0]})
            self.assertEqual(objs[1], {"label": "person", "box": [200.0, 60.0, 225.0, 130.0]})

            voc_path = Path(tmp) / "voc.xml"
            voc_path.write_text(
                """<annotation>
                <object><name>person</name>
                  <bndbox><xmin>12</xmin><ymin>22</ymin><xmax>42</xmax><ymax>82</ymax></bndbox>
                </object>
                </annotation>""",
                encoding="utf-8",
            )
            voc_objs = parse_kaist_annotation(voc_path)
            self.assertEqual(voc_objs, [{"label": "person", "box": [12.0, 22.0, 42.0, 82.0]}])


class KAISTDatasetAndLoaderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.img_root = self.tmp / "adlteam_kaist"
        self.ann_root = self.tmp / "ar_cnn_annotations"
        # Place splits directly inside annotation_root matching kaist-paired.zip layout!
        self.split_dir = self.ann_root / "kaist-paired" / "splits"
        self.split_dir.mkdir(parents=True)

        # Two pairs share the same frame basename I00019 across different videos!
        self.train_stems = [
            "set00/V000/I00010",
            "set00/V001/I00010",
            "set03/V000/I00010",
            "set03/V001/I00010",
        ]
        self.val_stems = [
            "set06/V000/I00019",
            "set06/V001/I00019",  # intentionally empty (no valid person)
            "set09/V000/I00019",
        ]
        (self.split_dir / "trainval.txt").write_text("\n".join(self.train_stems) + "\n", encoding="utf-8")
        (self.split_dir / "test.txt").write_text("\n".join(self.val_stems) + "\n", encoding="utf-8")

        _write_kaist_images(self.img_root, self.train_stems + self.val_stems, modality_dir_layout="adlteam")

        # Separate RGB vs LWIR AR-CNN .txt boxes matching kaist-paired.zip layout.
        wrapper = "kaist-paired/annotations"
        for stem in self.train_stems[:2]:
            _write_kaist_paired_txt(
                self.ann_root, stem, "visible",
                ["person 11 11 20 30 0 0 0 0 0 0 0"],
                wrapper=wrapper,
            )
            _write_kaist_paired_txt(
                self.ann_root, stem, "lwir",
                ["person 15 11 20 30 0 0 0 0 0 0 0"],
                wrapper=wrapper,
            )

        # Validation annotations: distinct boxes for visible vs lwir, and one empty image.
        _write_kaist_paired_txt(
            self.ann_root, "set06/V000/I00019", "visible",
            ["person 5 5 15 25 0 0 0 0 0 0 0"], wrapper=wrapper,
        )
        _write_kaist_paired_txt(
            self.ann_root, "set06/V000/I00019", "lwir",
            ["person 9 5 15 25 0 0 0 0 0 0 0"], wrapper=wrapper,
        )
        # Second val frame only has heavy-occluded person + people -> empty under D3T rules.
        _write_kaist_paired_txt(
            self.ann_root, "set06/V001/I00019", "visible",
            ["person 10 10 20 20 2 0 0 0 0 0 0", "people 5 5 30 30 0 0 0 0 0 0 0"],
            wrapper=wrapper,
        )
        _write_kaist_paired_txt(
            self.ann_root, "set06/V001/I00019", "lwir",
            ["person 10 10 20 20 2 0 0 0 0 0 0", "people 5 5 30 30 0 0 0 0 0 0 0"],
            wrapper=wrapper,
        )
        # Third val frame has cyclist -> mapped to person.
        _write_kaist_paired_txt(
            self.ann_root, "set09/V000/I00019", "visible",
            ["cyclist 21 21 16 26 0 0 0 0 0 0 0"], wrapper=wrapper,
        )
        _write_kaist_paired_txt(
            self.ann_root, "set09/V000/I00019", "lwir",
            ["cyclist 25 21 16 26 0 0 0 0 0 0 0"], wrapper=wrapper,
        )

    def test_disjoint_unpaired_loaders_and_modality_specific_boxes(self):
        # Note: split_dir intentionally omitted — must auto-resolve kaist-paired/splits/*.txt from annotation_root!
        cfg = TrainingConfig(
            data=DataConfig(
                root=str(self.img_root),
                dataset="kaist",
                annotation_root=str(self.ann_root),
            ),
            device="cpu",
        )
        cfg.loader.train.batch_size = 1
        cfg.loader.train.num_workers = 0
        cfg.loader.train.shuffle = False
        cfg.loader.train.drop_last = False
        cfg.loader.eval.batch_size = 1
        cfg.loader.eval.num_workers = 0

        self.assertEqual(cfg.model.num_classes, 1)
        self.assertEqual(cfg.model.class_names, ("person",))
        self.assertEqual(cfg.distill.class_min_hm_scales, (1.0,))

        loaders = build_dataloaders(cfg)
        rgb_ds = loaders["rgb_train"].dataset
        ir_ds = loaders["ir_train"].dataset
        ir_val_ds = loaders["ir_val"].dataset
        rgb_val_ds = loaders["rgb_val"].dataset

        # Strict unpaired train split
        self.assertEqual(rgb_ds.stems, self.train_stems[:2])
        self.assertEqual(ir_ds.sample_ids, self.train_stems[2:])
        self.assertTrue(set(rgb_ds.stems).isdisjoint(ir_ds.sample_ids))

        # IR training loader must NEVER read annotation files
        with mock.patch("data.kaist.parse_kaist_annotation", side_effect=AssertionError("IR train read GT")):
            ir_img, ir_stem = ir_ds[0]
        self.assertEqual(ir_img.shape, (3, 64, 64))
        self.assertEqual(ir_stem, self.train_stems[2])

        # D3T eval filters out empty frame set06/V001/I00019 -> 2 frames remain
        self.assertEqual(ir_val_ds.stems, ["set06/V000/I00019", "set09/V000/I00019"])
        self.assertEqual(rgb_val_ds.stems, ["set06/V000/I00019", "set09/V000/I00019"])

        # Visible and LWIR read their own modality-aligned AR-CNN boxes
        _, rgb_target, rgb_stem = rgb_val_ds[0]
        _, ir_target, ir_stem = ir_val_ds[0]
        self.assertEqual(rgb_stem, "set06/V000/I00019")
        self.assertEqual(ir_stem, "set06/V000/I00019")
        self.assertEqual(rgb_target["boxes"].tolist(), [[4.0, 4.0, 19.0, 29.0]])
        self.assertEqual(ir_target["boxes"].tolist(), [[8.0, 4.0, 23.0, 29.0]])
        self.assertEqual(ir_target["labels"].tolist(), [0])

        # Disabling nonempty_only retains all 3 test frames (full 2,252 mode)
        full_val = KAISTIRValDataset(
            str(self.img_root),
            split="validation",
            annotation_root=str(self.ann_root),
            split_dir=str(self.split_dir),
            nonempty_only=False,
        )
        self.assertEqual(full_val.stems, self.val_stems)
        self.assertEqual(full_val[1][1]["boxes"].shape, (0, 4))

    def test_kaggle_xml_annotations_pair_with_adlteam_images(self):
        xml_root = self.tmp / "suleimanq_kaist_annotations"
        _write_kaist_xml(
            xml_root,
            "set06/V000/I00019",
            "<object><name>person</name><occlusion>0</occlusion>"
            "<bndbox><x>10</x><y>12</y><w>18</w><h>32</h></bndbox></object>",
        )
        _write_kaist_xml(xml_root, "set06/V001/I00019", "")
        _write_kaist_xml(
            xml_root,
            "set09/V000/I00019",
            "<object><name>cyclist</name><occlusion>0</occlusion>"
            "<bndbox><x>20</x><y>14</y><w>16</w><h>28</h></bndbox></object>",
        )
        val_ds = KAISTIRValDataset(
            str(self.img_root),
            split="validation",
            annotation_root=str(xml_root),
            split_dir=str(self.split_dir),
            nonempty_only=True,
        )
        self.assertEqual(val_ds.stems, ["set06/V000/I00019", "set09/V000/I00019"])
        self.assertEqual(val_ds[0][1]["boxes"].tolist(), [[10.0, 12.0, 28.0, 44.0]])
        self.assertEqual(val_ds[1][1]["boxes"].tolist(), [[20.0, 14.0, 36.0, 42.0]])

    def test_ir_annotation_reader_and_fixed_subset_handle_duplicate_frame_basenames(self):
        ir_ds = KAISTIRDataset(
            str(self.img_root), split="validation", annotation_root=str(self.ann_root)
        )
        reader = KAISTIRAnnotationReader(str(self.img_root), annotation_root=str(self.ann_root))
        indices = select_fixed_ir_subset(
            ir_ds.ir_paths, reader, sample_size=2, seed=0, sample_ids=ir_ds.sample_ids
        )
        self.assertEqual(len(indices), 2)

        # Verify horizontal flip on width=64: [8, 4, 23, 29] -> [64-23, 4, 64-8, 29] = [41, 4, 56, 29]
        rec_flipped, rec_missing = reader.read(
            ("set06/V000/I00019", "set11/V000/I99999"),
            ((64, 64), (64, 64)),
            hflipped=True,
        )
        self.assertEqual(rec_flipped.status, "available")
        self.assertEqual(rec_flipped.target["boxes"].tolist(), [[41.0, 4.0, 56.0, 29.0]])
        self.assertEqual(rec_missing.status, "missing")

    def test_cli_config_parity_and_notebook_support_for_kaist(self):
        cli_args = parse_args([
            "--dataset", "kaist",
            "--data_root", str(self.img_root),
            "--annotation-root", str(self.ann_root),
            "--split-dir", str(self.split_dir),
            "--total_iters", "10",
        ])
        cli_cfg = build_training_config(cli_args)
        direct_cfg = TrainingConfig(
            total_iters=10,
            data=DataConfig(
                root=str(self.img_root),
                dataset="kaist",
                annotation_root=str(self.ann_root),
                split_dir=str(self.split_dir),
            ),
        )
        self.assertEqual(asdict(cli_cfg), asdict(direct_cfg))
        self.assertEqual(cli_cfg.model.num_classes, 1)
        self.assertEqual(cli_cfg.model.class_names, ("person",))
        self.assertEqual(cli_cfg.distill.class_min_hm_scales, (1.0,))

        counts = notebook_support.validate_dataset(
            str(self.img_root),
            batch_size=1,
            dataset="kaist",
            annotation_root=str(self.ann_root),
            split_dir=str(self.split_dir),
        )
        self.assertEqual(counts, {"rgb_train": 2, "ir_train": 2, "ir_validation": 2})

        nb_args = notebook_support.make_training_args({
            "dataset": "kaist",
            "data_root": str(self.img_root),
            "annotation_root": str(self.ann_root),
            "split_dir": str(self.split_dir),
            "output_dir": str(self.tmp / "out"),
            "kaist_include_empty_val": True,
        })
        nb_cfg = build_training_config(nb_args)
        self.assertEqual(nb_cfg.data.dataset, "kaist")
        self.assertFalse(nb_cfg.data.kaist_eval_nonempty_only)

    def test_end_to_end_kaist_training_checkpoint_and_coco_evaluation(self):
        out_dir = self.tmp / "kaist_out"
        # End-to-end training & COCO eval without passing --split-dir (auto-discovered from annotation_root)
        cfg = TrainingConfig(
            model=FCOSModelConfig(
                num_classes=1,
                class_names=("person",),
                weights=None,
                pretrained_backbone=False,
                classification_init_mode=ClassificationInitMode.RANDOM_HEAD,
                min_sizes=(64,),
                max_size=128,
            ),
            data=DataConfig(
                root=str(self.img_root),
                dataset="kaist",
                annotation_root=str(self.ann_root),
                rgb_rfs_threshold=0.0,
            ),
            pseudo_label_eval=PseudoLabelEvalConfig(enabled=True, interval=2, sample_size=2, subset_seed=0),
            total_iters=2,
            eval_period=2,
            log_interval=1,
            checkpoint_period=2,
            output_dir=str(out_dir),
            device="cpu",
            workflow="curriculum",
            intermediate_domain="saga",
        )
        cfg.loader.train.batch_size = 1
        cfg.loader.train.num_workers = 0
        cfg.loader.train.shuffle = False
        cfg.loader.train.drop_last = False
        cfg.loader.eval.batch_size = 1
        cfg.loader.eval.num_workers = 0
        cfg.curriculum.phase1_end = 1
        cfg.curriculum.phase2_end = 2
        cfg.curriculum.phase3_end = 2
        cfg.ema.start_steps = 1

        def tiny_fcos_model(effective_config, **kwargs):
            return build_fcos_model(
                effective_config,
                base_detector=FCOS(TinyBackbone(), num_classes=91, min_size=64, max_size=128),
            )

        with mock.patch("models.fcos_models.build_fcos_model", side_effect=tiny_fcos_model):
            trainer = build_training(cfg, logger=logging.getLogger("test_kaist"))
            trainer.train()
            trainer.save_checkpoint("final_model.pth")

        ckpt_path = out_dir / "final_model.pth"
        self.assertTrue(ckpt_path.is_file())
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.assertEqual(saved["metadata"]["model"]["num_classes"], 1)
        self.assertEqual(tuple(saved["metadata"]["model"]["class_names"]), ("person",))

        class FakeCOCO:
            def __init__(self):
                self.dataset = {}

            def createIndex(self):
                pass

            def loadRes(self, detections):
                return FakeCOCO()

        class FakeCOCOeval:
            def __init__(self, gt, dt, iou_type):
                self.params = types.SimpleNamespace(
                    catIds=[], imgIds=[], areaRngLbl=["all"], maxDets=[1, 10, 100],
                    iouThrs=np.array([0.5, 0.75]),
                )
                self.stats = np.full(12, 0.42, dtype=float)
                self.eval = {"precision": np.full((2, 2, 1, 1, 3), 0.42, dtype=float)}

            def evaluate(self):
                pass

            def accumulate(self):
                pass

            def summarize(self):
                pass

        fake_pycoco = types.ModuleType("pycocotools")
        fake_coco_mod = types.ModuleType("pycocotools.coco")
        fake_coco_mod.COCO = FakeCOCO
        fake_eval_mod = types.ModuleType("pycocotools.cocoeval")
        fake_eval_mod.COCOeval = FakeCOCOeval

        metrics_out = out_dir / "kaist_coco.json"
        eval_args = evaluate_coco.parse_args([
            "--checkpoint", str(ckpt_path),
            "--dataset", "kaist",
            "--data-root", str(self.img_root),
            "--annotation-root", str(self.ann_root),
            "--domain", "ir",
            "--model-key", "all",
            "--batch-size", "1",
            "--workers", "0",
            "--device", "cpu",
            "--output", str(metrics_out),
        ])
        with (
            mock.patch.dict(sys.modules, {
                "pycocotools": fake_pycoco,
                "pycocotools.coco": fake_coco_mod,
                "pycocotools.cocoeval": fake_eval_mod,
            }),
            mock.patch("evaluate_coco.build_fcos_model", side_effect=tiny_fcos_model),
        ):
            results = evaluate_coco.evaluate(eval_args)

        self.assertEqual(set(results), {"student", "ir_teacher", "rgb_teacher"})
        self.assertAlmostEqual(results["student"]["AP50/person"], 0.42)
        self.assertTrue(metrics_out.is_file())
        saved_json = json.loads(metrics_out.read_text(encoding="utf-8"))
        self.assertAlmostEqual(saved_json["ir_teacher"]["AP50/person"], 0.42)


if __name__ == "__main__":
    unittest.main()
