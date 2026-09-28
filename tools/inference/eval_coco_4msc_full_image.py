"""Evaluate sliced D-FINE detections on full COCO images.

Fixed metrics use class-aware, score-sorted, one-to-one greedy matching at
IoU 0.50, 0.75, and --eval-iou-thr. Precision, recall, and F1 are computed
from the SAME TP/FP/FN counts after filtering scores >= --score-thr.
As in the SDK matcher, every annotation is an individual target; COCO's
special crowd/ignore matching is used only in the separate COCO AP report.

COCO evaluates all submitted detections by default (--max-dets 0). Its AP
uses predictions above --prediction-score-thr, which defaults to --score-thr.
For a broader AP curve, use --prediction-score-thr 0.001 --score-thr 0.5.
No evaluation can recover candidates already discarded by the model or NMS.

ONNX requires numpy, Pillow, sahi, onnxruntime(-gpu), and faster-coco-eval.
PyTorch checkpoints additionally require torch and the D-FINE repository.
Place this script in D-FINE/tools/inference/ or run from the repository root.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from faster_coco_eval import COCO, COCOeval_faster
from PIL import Image, ImageDraw
from sahi.postprocess.combine import NMMPostprocess, NMSPostprocess
from sahi.prediction import ObjectPrediction
from sahi.slicing import slice_image

LOGGER = logging.getLogger("dfine-eval")
DEFAULT_CLASSES = ("column", "girder", "beam", "post")
Box = tuple[float, float, float, float]
GroundTruth = tuple[int, Box]


@dataclass(frozen=True)
class Detection:
    label: int
    xyxy: Box
    score: float


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: Counts) -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    def metrics(self) -> dict:
        tp, fp, fn = self.tp, self.fp, self.fn
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        }





class ONNXDFINE:
    """Named ONNX inputs/outputs, explicit CUDA device, partial-batch padding."""

    def __init__(self, path: Path, device: str):
        import onnxruntime as ort

        if device == "cpu":
            providers = ["CPUExecutionProvider"]
        elif device == "cuda" or device.startswith("cuda:"):
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError(
                    "CUDA is unavailable in ONNX Runtime; install "
                    "onnxruntime-gpu or use --device cpu."
                )
            device_id = int(device.split(":", 1)[1]) if ":" in device else 0
            providers = [
                ("CUDAExecutionProvider", {"device_id": device_id}),
                "CPUExecutionProvider",
            ]
        else:
            raise ValueError("ONNX supports --device cpu, cuda, or cuda:N")

        self.session = ort.InferenceSession(str(path), providers=providers)
        if (
            device.startswith("cuda")
            and "CUDAExecutionProvider" not in self.session.get_providers()
        ):
            raise RuntimeError("ONNX Runtime could not initialize CUDA")
        inputs = {item.name: item for item in self.session.get_inputs()}
        outputs = {item.name for item in self.session.get_outputs()}
        if set(inputs) != {"images", "orig_target_sizes"} or not {
            "labels",
            "boxes",
            "scores",
        }.issubset(outputs):
            raise ValueError(
                "Expected D-FINE inputs images/orig_target_sizes and outputs labels/boxes/scores"
            )

        dtypes = {
            "tensor(float)": np.float32,
            "tensor(float16)": np.float16,
            "tensor(int64)": np.int64,
            "tensor(int32)": np.int32,
        }
        self.image_dtype = dtypes[inputs["images"].type]
        self.size_dtype = dtypes[inputs["orig_target_sizes"].type]
        self.image_shape = inputs["images"].shape
        if len(self.image_shape) != 4:
            raise ValueError(f"Expected NCHW input, got {self.image_shape}")
        batches = {
            item.shape[0]
            for item in inputs.values()
            if isinstance(item.shape[0], int) and item.shape[0] > 0
        }
        if len(batches) > 1:
            raise ValueError(f"Inconsistent ONNX batch dimensions: {batches}")
        self.fixed_batch = next(iter(batches), None)
        LOGGER.info("ONNX providers: %s; input: %s", self.session.get_providers(), self.image_shape)

    def __call__(self, images: np.ndarray, sizes: np.ndarray):
        count = len(images)
        for actual, expected in zip(images.shape[1:], self.image_shape[1:]):
            if isinstance(expected, int) and expected > 0 and actual != expected:
                raise ValueError(f"Input {images.shape} does not match ONNX {self.image_shape}")
        if self.fixed_batch:
            if count > self.fixed_batch:
                raise ValueError(
                    f"Use --batch-size {self.fixed_batch} or smaller for this ONNX model"
                )
            padding = self.fixed_batch - count
            if padding:
                images = np.concatenate([images, np.repeat(images[-1:], padding, axis=0)])
                sizes = np.concatenate([sizes, np.repeat(sizes[-1:], padding, axis=0)])
        outputs = self.session.run(
            ["labels", "boxes", "scores"],
            {
                "images": np.ascontiguousarray(images, dtype=self.image_dtype),
                "orig_target_sizes": np.ascontiguousarray(sizes, dtype=self.size_dtype),
            },
        )
        return tuple(output[:count] for output in outputs)


class TorchDFINE:
    """Return the same NumPy outputs as ONNX, using deployed D-FINE modules."""

    def __init__(self, path: Path, config: Path, device: str, fp16: bool):
        import torch
        from src.core import YAMLConfig

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA is unavailable; use --device cpu")
        self.fp16 = fp16
        cfg = YAMLConfig(str(config), resume=str(path))
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        # Load only checkpoints you trust; D-FINE checkpoints can contain Python objects.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = checkpoint["ema"]["module"] if checkpoint.get("ema") else checkpoint["model"]
        model = cfg.model
        model.load_state_dict(state)
        self.model = model.deploy().to(self.device).eval()
        self.postprocessor = cfg.postprocessor.deploy().to(self.device).eval()

    def __call__(self, images: np.ndarray, sizes: np.ndarray):
        torch = self.torch
        dtype = torch.float16 if self.device.type == "cuda" else torch.bfloat16
        amp = torch.autocast(self.device.type, dtype=dtype) if self.fp16 else nullcontext()
        with torch.inference_mode(), amp:
            outputs = self.model(torch.from_numpy(images).to(self.device))
            labels, boxes, scores = self.postprocessor(
                outputs, orig_target_sizes=torch.from_numpy(sizes).to(self.device)
            )
        return (labels.cpu().numpy(), boxes.float().cpu().numpy(), scores.float().cpu().numpy())


class SahiDFineDetector:
    """Slice, pad, resize, infer, restore coordinates, and merge per class."""

    def __init__(
        self,
        model,
        *,
        input_size=1280,
        slice_size=640,
        overlap_ratio=0.25,
        score_threshold=0.5,
        merge_iou_thr=0.2,
        batch_size=2,
        min_tile_area_ratio=0.0,
        merge_method="nms",
        class_agnostic=False,
    ):
        if min(input_size, slice_size, batch_size) <= 0:
            raise ValueError("input_size, slice_size, and batch_size must be positive")
        if not 0 <= overlap_ratio < 1:
            raise ValueError("overlap_ratio must be in [0, 1)")
        for name, value in (
            ("score_threshold", score_threshold),
            ("merge_iou_thr", merge_iou_thr),
            ("min_tile_area_ratio", min_tile_area_ratio),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if merge_method not in {"nms", "nmm"}:
            raise ValueError("merge_method must be nms or nmm")
        self.model = model
        self.input_size = input_size
        self.slice_size = slice_size
        self.overlap_ratio = overlap_ratio
        self.score_threshold = score_threshold
        self.merge_iou_thr = merge_iou_thr
        self.batch_size = batch_size
        self.min_tile_area_ratio = min_tile_area_ratio
        self.merge_method = merge_method
        self.class_agnostic = class_agnostic
        processor = NMSPostprocess if merge_method == "nms" else NMMPostprocess
        self.postprocess = processor(
            match_threshold=merge_iou_thr, match_metric="IOU", class_agnostic=class_agnostic
        )

    def _prepare_tile(self, tile: np.ndarray) -> np.ndarray:
        image = Image.fromarray(tile).convert("RGB")
        if image.size != (self.slice_size, self.slice_size):
            canvas = Image.new("RGB", (self.slice_size, self.slice_size), "white")
            canvas.paste(image, (0, 0))
            image = canvas
        image = image.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0

    def predict(self, image: Image.Image) -> list[Detection]:
        image = image.convert("RGB")
        width, height = image.size
        sliced = slice_image(
            image,
            slice_height=self.slice_size,
            slice_width=self.slice_size,
            overlap_height_ratio=self.overlap_ratio,
            overlap_width_ratio=self.overlap_ratio,
            auto_slice_resolution=False,
            verbose=False,
        )
        tiles = []
        for item in sliced.sliced_image_list:
            th, tw = item.image.shape[:2]
            if (
                list(item.starting_pixel) != [0, 0]
                and tw * th < self.min_tile_area_ratio * self.slice_size**2
            ):
                continue
            tiles.append(item)

        full_image_predictions = []
        for start in range(0, len(tiles), self.batch_size):
            chunk = tiles[start : start + self.batch_size]
            images = np.stack([self._prepare_tile(item.image) for item in chunk])
            # Model input is 1280; exported boxes are requested in 640 tile pixels.
            sizes = np.full((len(chunk), 2), self.slice_size, dtype=np.int64)
            labels, boxes, scores = self.model(images, sizes)
            if (
                boxes.ndim != 3
                or boxes.shape[0] != len(chunk)
                or boxes.shape[-1] != 4
                or labels.shape != boxes.shape[:2]
                or scores.shape != labels.shape
            ):
                raise ValueError(
                    f"Unexpected model outputs: {labels.shape}, {boxes.shape}, {scores.shape}"
                )
            for item, lab, bx, sc in zip(chunk, labels, boxes, scores):
                th, tw = item.image.shape[:2]
                keep = (
                    np.isfinite(bx).all(axis=1)
                    & np.isfinite(sc)
                    & (sc >= self.score_threshold)
                    & (bx[:, 2] > bx[:, 0])
                    & (bx[:, 3] > bx[:, 1])
                )
                for label, box, score in zip(lab[keep], bx[keep], sc[keep]):
                    x1, y1, x2, y2 = box
                    x1, x2 = np.clip([x1, x2], 0, tw)
                    y1, y2 = np.clip([y1, y2], 0, th)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    prediction = ObjectPrediction(
                        bbox=[float(x1), float(y1), float(x2), float(y2)],
                        category_id=int(label),
                        score=float(score),
                        shift_amount=list(map(int, item.starting_pixel)),
                    )
                    full_image_predictions.append(prediction.get_shifted_object_prediction())

        if not full_image_predictions:
            return []
        detections = []
        for prediction in self.postprocess(full_image_predictions):
            x1, y1, x2, y2 = prediction.bbox.to_xyxy()
            x1, x2 = np.clip([x1, x2], 0, width)
            y1, y2 = np.clip([y1, y2], 0, height)
            if x2 > x1 and y2 > y1:
                detections.append(
                    Detection(
                        int(prediction.category.id),
                        (float(x1), float(y1), float(x2), float(y2)),
                        float(prediction.score.value),
                    )
                )
        return sorted(detections, key=lambda detection: detection.score, reverse=True)


def build_label_mapper(
    coco: COCO, label_style: str, class_names: tuple[str, ...]
) -> tuple[Callable[[int], int], str]:
    categories = coco.loadCats(coco.getCatIds())
    name_to_id = {cat["name"]: int(cat["id"]) for cat in categories}
    category_ids = set(name_to_id.values())
    if len(name_to_id) != len(categories):
        raise ValueError("COCO category names must be unique")
    if label_style == "auto":
        if not all(name in name_to_id for name in class_names):
            raise ValueError(
                "Cannot infer label mapping; set --label-style and --model-class-names"
            )
        label_style = "index"
    if label_style == "index":
        missing = set(class_names) - name_to_id.keys()
        if missing:
            raise ValueError(f"Model classes missing from COCO categories: {sorted(missing)}")
        mapping = {index: name_to_id[name] for index, name in enumerate(class_names)}
    elif label_style == "category_id":
        mapping = {cat_id: cat_id for cat_id in category_ids}
    elif label_style == "mscoco":
        from src.data.dataset import mscoco_label2category

        mapping = dict(mscoco_label2category)
    else:
        raise ValueError(f"Unknown label style: {label_style}")

    def mapper(label: int) -> int | None:
        cat_id = mapping.get(int(label))
        return int(cat_id) if cat_id in category_ids else None

    LOGGER.info("Label style: %s; mapping: %s", label_style, mapping)
    return mapper, label_style


def match_class(gts: list[Box], detections: list[Detection], iou_thr: float) -> Counts:
    """Greedy one-to-one matching; duplicate predictions count as false positives."""
    if not gts:
        return Counts(fp=len(detections))
    boxes = np.asarray(gts, dtype=np.float64)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    matched = np.zeros(len(boxes), dtype=bool)
    tp = 0
    for prediction in sorted(detections, key=lambda detection: detection.score, reverse=True):
        box = np.asarray(prediction.xyxy)
        wh = np.maximum(0, np.minimum(boxes[:, 2:], box[2:]) - np.maximum(boxes[:, :2], box[:2]))
        intersection = wh[:, 0] * wh[:, 1]
        union = areas + (box[2] - box[0]) * (box[3] - box[1]) - intersection
        ious = np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)
        ious[matched] = -1
        best = int(np.argmax(ious))
        if ious[best] >= iou_thr:
            matched[best] = True
            tp += 1
    return Counts(tp=tp, fp=len(detections) - tp, fn=len(gts) - tp)


def valid_mean(values: np.ndarray) -> float | None:
    valid = values[values >= 0]
    return float(valid.mean()) if valid.size else None


def evaluate_coco(coco_gt: COCO, results: list[dict], max_dets: int = 0) -> dict:
    """COCO AP/recall; max_dets=0 retains every submitted detection."""
    if results:
        coco_dt = coco_gt.loadRes(results)
    else:
        coco_dt = COCO()
        coco_dt.dataset = {
            "images": coco_gt.dataset["images"],
            "categories": coco_gt.dataset["categories"],
            "annotations": [],
        }
        coco_dt.createIndex()
    per_image = Counter(prediction["image_id"] for prediction in results)
    limit = max_dets or max(100, max(per_image.values(), default=0))
    evaluator = COCOeval_faster(coco_gt, coco_dt, iouType="bbox")
    evaluator.params.imgIds = sorted(coco_gt.getImgIds())
    evaluator.params.maxDets = sorted(set([1, min(10, limit), limit]))
    evaluator.evaluate()
    evaluator.accumulate()
    # Read the actual cap axis directly; avoid summaries hardcoded to 100.
    precision = evaluator.eval["precision"]
    recall = evaluator.eval["recall"]
    area = evaluator.params.areaRngLbl.index("all")
    i50 = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.5))[0])
    i75 = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.75))[0])
    per_class = {}
    for index, category in enumerate(coco_gt.loadCats(evaluator.params.catIds)):
        per_class[category["name"]] = {
            "ap": valid_mean(precision[:, :, index, area, -1]),
            "ap50": valid_mean(precision[i50, :, index, area, -1]),
            "ap75": valid_mean(precision[i75, :, index, area, -1]),
            "coco_recall50": valid_mean(recall[i50, index : index + 1, area, -1]),
            "coco_recall75": valid_mean(recall[i75, index : index + 1, area, -1]),
        }
    return {
        "max_dets": limit,
        "all_submitted_detections": max_dets == 0,
        "overall": {
            "mAP": valid_mean(precision[:, :, :, area, -1]),
            "ap50": valid_mean(precision[i50, :, :, area, -1]),
            "ap75": valid_mean(precision[i75, :, :, area, -1]),
        },
        "per_class": per_class,
    }


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def evaluate(
    detector: SahiDFineDetector,
    image_dir: Path,
    annotation_file: Path,
    *,
    score_thr=0.5,
    eval_iou_thr=0.5,
    label_style="index",
    class_names=DEFAULT_CLASSES,
    max_dets=0,
    vis_dir=None,
    predictions_file=None,
) -> dict:
    if not 0 < eval_iou_thr <= 1:
        raise ValueError("eval_iou_thr must be in (0, 1]")
    if not 0 <= detector.score_threshold <= score_thr <= 1:
        raise ValueError("Require 0 <= prediction score threshold <= fixed score threshold <= 1")
    if max_dets < 0:
        raise ValueError("max_dets must be 0 (all detections) or positive")
    coco_gt = COCO(str(annotation_file))
    images = coco_gt.loadImgs(sorted(coco_gt.getImgIds()))
    categories = coco_gt.loadCats(sorted(coco_gt.getCatIds()))
    if not images or not categories:
        raise ValueError("COCO annotations must contain images and categories")
    missing = [
        image_dir / info["file_name"]
        for info in images
        if not (image_dir / info["file_name"]).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"{len(missing)} COCO images missing; first: {missing[0]}")
    mapper, label_style = build_label_mapper(coco_gt, label_style, tuple(class_names))
    category_ids = {int(category["id"]) for category in categories}
    flagged = sum(
        bool(ann.get("iscrowd") or ann.get("ignore"))
        for ann in coco_gt.dataset.get("annotations", [])
    )
    if flagged:
        LOGGER.warning(
            "%d crowd/ignore annotations: fixed metrics treat each as one target "
            "(SDK convention); COCO AP uses its crowd/ignore rules.",
            flagged,
        )

    thresholds = sorted({0.5, 0.75, float(eval_iou_thr)})
    counts = {iou: {cat_id: Counts() for cat_id in category_ids} for iou in thresholds}
    results, per_image = [], []
    total_gt = total_pred = 0
    for number, info in enumerate(images, 1):
        with Image.open(image_dir / info["file_name"]) as opened:
            image = opened.convert("RGB")
        expected = (info.get("width"), info.get("height"))
        if None not in expected and image.size != expected:
            raise ValueError(
                f"Image size mismatch for {info['file_name']}: {image.size} != {expected}"
            )
        gts = []
        for ann in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[info["id"]])):
            x, y, w, h = map(float, ann["bbox"])
            if not np.isfinite([x, y, w, h]).all() or w <= 0 or h <= 0:
                raise ValueError(f"Invalid bounding box in annotation {ann['id']}")
            cat_id = int(ann["category_id"])
            if cat_id not in category_ids:
                raise ValueError(f"Unknown category {cat_id} in annotation {ann['id']}")
            gts.append((cat_id, (x, y, x + w, y + h)))

        mapped = []
        for det in detector.predict(image):
            cat_id = mapper(det.label)
            if cat_id is None:
                continue
            mapped.append(Detection(cat_id, det.xyxy, det.score))
        fixed_predictions = [det for det in mapped if det.score >= score_thr]
        total_gt += len(gts)
        total_pred += len(fixed_predictions)
        for det in mapped:
            x1, y1, x2, y2 = det.xyxy
            results.append(
                {
                    "image_id": int(info["id"]),
                    "category_id": det.label,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": det.score,
                }
            )

        gt_by_class, pred_by_class = defaultdict(list), defaultdict(list)
        for cat_id, box in gts:
            gt_by_class[cat_id].append(box)
        for det in fixed_predictions:
            pred_by_class[det.label].append(det)
        image_counts = Counts()
        for iou in thresholds:
            for cat_id in category_ids:
                matches = match_class(gt_by_class[cat_id], pred_by_class[cat_id], iou)
                counts[iou][cat_id].add(matches)
                if iou == eval_iou_thr:
                    image_counts.add(matches)
        per_image.append(
            {
                "image_id": info["id"],
                "image": info["file_name"],
                "num_gt": len(gts),
                "num_pred": len(fixed_predictions),
                **image_counts.metrics(),
            }
        )
        if vis_dir is not None:
            canvas = image.copy()
            draw = ImageDraw.Draw(canvas)
            for _, box in gts:
                draw.rectangle(box, outline="red", width=3)
            for det in fixed_predictions:
                draw.rectangle(det.xyxy, outline="green", width=2)
            destination = vis_dir / info["file_name"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(destination)
        LOGGER.info(
            "Evaluated %d/%d: %s (GT=%d, predictions=%d)",
            number,
            len(images),
            info["file_name"],
            len(gts),
            len(fixed_predictions),
        )

    if predictions_file is not None:
        save_json(predictions_file, results)
    fixed = {}
    for iou in thresholds:
        overall = Counts()
        for value in counts[iou].values():
            overall.add(value)
        fixed[str(iou)] = {
            "overall": overall.metrics(),
            "per_class": {cat["name"]: counts[iou][cat["id"]].metrics() for cat in categories},
        }
    coco = evaluate_coco(coco_gt, results, max_dets)
    primary = fixed[str(float(eval_iou_thr))]
    return {
        "images": len(images),
        "input_size": [detector.input_size, detector.input_size],
        "slice_size": detector.slice_size,
        "overlap_ratio": detector.overlap_ratio,
        "score_thr": score_thr,
        "score_comparison": ">=",
        "prediction_score_thr": detector.score_threshold,
        "merge_iou_thr": detector.merge_iou_thr,
        "merge_method": detector.merge_method,
        "class_agnostic": detector.class_agnostic,
        "min_tile_area_ratio": detector.min_tile_area_ratio,
        "eval_iou_thr": eval_iou_thr,
        "label_style": label_style,
        "model_class_names": list(class_names),
        "total_gt": total_gt,
        "total_pred": total_pred,
        "total_coco_predictions": len(results),
        **primary["overall"],
        **coco["overall"],
        "per_class": primary["per_class"],
        "fixed": fixed,
        "coco": coco,
        "per_image": per_image,
    }


def print_report(metrics: dict) -> None:
    for iou, table in metrics["fixed"].items():
        print(
            f"\nFixed metrics: IoU >= {float(iou):.2f}, score >= {metrics['score_thr']:g}, all detections"
        )
        print(
            f"{'Class':<16} {'TP':>7} {'FP':>7} {'FN':>7} {'Precision':>10} {'Recall':>10} {'F1':>10}"
        )
        for name, row in [*table["per_class"].items(), ("ALL (micro)", table["overall"])]:
            print(
                f"{name:<16} {row['tp']:>7} {row['fp']:>7} {row['fn']:>7} "
                f"{row['precision']:>10.4f} {row['recall']:>10.4f} {row['f1']:>10.4f}"
            )
    coco = metrics["coco"]
    print(
        f"\nCOCO metrics: area=all, max_dets={coco['max_dets']}, "
        f"submitted scores >= {metrics['prediction_score_thr']:g}"
    )
    print(f"{'Class':<16} {'AP@[.5:.95]':>12} {'AP@.5':>10} {'AP@.75':>10}")
    rows = {
        **coco["per_class"],
        "ALL (mean)": {
            "ap": coco["overall"]["mAP"],
            "ap50": coco["overall"]["ap50"],
            "ap75": coco["overall"]["ap75"],
        },
    }
    for name, row in rows.items():
        values = ["-" if row[key] is None else f"{row[key]:.4f}" for key in ("ap", "ap50", "ap75")]
        print(f"{name:<16} {values[0]:>12} {values[1]:>10} {values[2]:>10}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-c", "--config", type=Path, help="D-FINE YAML; required for PyTorch")
    parser.add_argument("-r", "--resume", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backend", choices=["auto", "torch", "onnx"], default="auto")
    parser.add_argument("--input-size", type=int, default=1280, help="Square model input size")
    parser.add_argument("--slice-size", type=int, default=640)
    parser.add_argument("--overlap-ratio", type=float, default=0.25)
    parser.add_argument(
        "--score-thr", type=float, default=0.5, help="Confidence cutoff for fixed P/R/F1 (>=)"
    )
    parser.add_argument(
        "--prediction-score-thr",
        type=float,
        default=None,
        help="Inference/AP score floor; defaults to --score-thr; must not exceed it",
    )
    parser.add_argument(
        "--eval-iou-thr",
        type=float,
        default=0.5,
        help="Primary fixed IoU; also report 0.5 and 0.75",
    )
    parser.add_argument("--merge-iou-thr", type=float, default=0.2)
    parser.add_argument("--merge-method", choices=["nms", "nmm"], default="nms")
    parser.add_argument("--class-agnostic", action="store_true", help="Merge boxes across classes")
    parser.add_argument(
        "--min-tile-area-ratio",
        type=float,
        default=0.0,
        help="Discard small non-origin tiles; 0 keeps all tiles, matching SDK slicing",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--fp16", action="store_true", help="PyTorch autocast only")
    parser.add_argument(
        "--label-style", choices=["auto", "index", "category_id", "mscoco"], default="index"
    )
    parser.add_argument(
        "--model-class-names",
        default=",".join(DEFAULT_CLASSES),
        help="Comma-separated names in MODEL output order",
    )
    parser.add_argument(
        "--max-dets",
        type=int,
        default=0,
        help="COCO cap only; 0 evaluates all submitted detections",
    )
    parser.add_argument("--top-k-worst", type=int, default=20)
    parser.add_argument("--save-preds", type=Path)
    parser.add_argument("--save-json", type=Path)
    parser.add_argument("--vis-dir", type=Path)
    args = parser.parse_args()
    if args.backend == "auto":
        args.backend = "onnx" if args.resume.suffix.lower() == ".onnx" else "torch"
    if args.backend == "torch" and args.config is None:
        parser.error("PyTorch checkpoints require --config")
    if args.backend == "onnx" and args.fp16:
        parser.error(
            "--fp16 controls PyTorch autocast; ONNX precision is determined by its exported graph"
        )
    if not args.resume.is_file():
        parser.error(f"Model not found: {args.resume}")
    if args.backend == "torch" and not args.config.is_file():
        parser.error(f"Config not found: {args.config}")
    args.model_class_names = tuple(name.strip() for name in args.model_class_names.split(","))
    if not all(args.model_class_names) or len(set(args.model_class_names)) != len(
        args.model_class_names
    ):
        parser.error("--model-class-names must contain unique nonempty names")
    if args.prediction_score_thr is None:
        args.prediction_score_thr = args.score_thr
    if not 0 <= args.prediction_score_thr <= args.score_thr <= 1:
        parser.error("Require 0 <= prediction-score-thr <= score-thr <= 1")
    if not 0 < args.eval_iou_thr <= 1 or args.max_dets < 0 or args.top_k_worst < 0:
        parser.error("Require 0 < eval-iou-thr <= 1, max-dets >= 0, and top-k-worst >= 0")
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args()
    
    model = (
        ONNXDFINE(args.resume, args.device)
        if args.backend == "onnx"
        else TorchDFINE(args.resume, args.config, args.device, args.fp16)
    )
    detector = SahiDFineDetector(
        model,
        input_size=args.input_size,
        slice_size=args.slice_size,
        overlap_ratio=args.overlap_ratio,
        score_threshold=args.prediction_score_thr,
        merge_iou_thr=args.merge_iou_thr,
        batch_size=args.batch_size,
        min_tile_area_ratio=args.min_tile_area_ratio,
        merge_method=args.merge_method,
        class_agnostic=args.class_agnostic,
    )
    metrics = evaluate(
        detector,
        args.images,
        args.annotations,
        score_thr=args.score_thr,
        eval_iou_thr=args.eval_iou_thr,
        label_style=args.label_style,
        class_names=args.model_class_names,
        max_dets=args.max_dets,
        vis_dir=args.vis_dir,
        predictions_file=args.save_preds,
    )
    metrics["backend"] = args.backend
    metrics["checkpoint"] = str(args.resume)
    print_report(metrics)
    if args.top_k_worst:
        print(f"\nWorst images at IoU {args.eval_iou_thr:g}:")
        worst = sorted(metrics["per_image"], key=lambda row: (row["fn"], row["fp"]), reverse=True)
        for row in worst[: args.top_k_worst]:
            print(f"{row['image']}: TP={row['tp']}, FP={row['fp']}, FN={row['fn']}")
    if args.save_json is not None:
        save_json(args.save_json, metrics)
        print(f"\nSaved metrics: {args.save_json}")


if __name__ == "__main__":
    main()
