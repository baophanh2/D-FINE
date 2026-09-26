from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageDraw

from sahi.postprocess.combine import NMMPostprocess, NMSPostprocess
from sahi.prediction import ObjectPrediction
from sahi.slicing import slice_image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.core import YAMLConfig
from src.data.dataset import mscoco_label2category
from faster_coco_eval import COCO, COCOeval_faster
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("dfine-full-image-eval")

# Model output labels are class indices 0..N-1. For a custom dataset whose COCO
# categories have their own numeric ids, index -> name -> COCO category id.
# Override via --model-class-names (comma separated) if your classes differ.
LABELS = ["column", "girder", "beam", "post"]

INPUT_SIZE_DEFAULT = 1280   # match the size used at training
SLICE_SIZE_DEFAULT = 640
OVERLAP_RATIO_DEFAULT = 0.25
# Keep the score threshold low so the precision/recall curve is not truncated.
SCORE_THRESHOLD_DEFAULT = 0.5
MERGE_IOU_THR_DEFAULT = 0.2
# Merge strategy (a SAHI postprocessor):
#   nms - per-class Non-Max Suppression (default, keeps only the max-score box)
#   nmm - per-class Non-Max Merging (union bbox of the cluster, keeps max score)
MERGE_METHOD_DEFAULT = "nms"
MERGE_CLASS_AGNOSTIC_DEFAULT = False
# SAHI-style min_area_ratio: skip border tiles whose in-image area is below this
# fraction of a full slice (0 = keep every tile).
MIN_AREA_RATIO_DEFAULT = 0.75


# ----------------------------------------------------------------------
# Data structures + model loading
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class Detection:
    label: int
    xyxy: tuple[float, float, float, float]
    score: float


class DeployedDFINE(nn.Module):
    """Deployed D-FINE: input images -> (labels, boxes, scores) tensors."""

    def __init__(self, cfg: YAMLConfig):
        super().__init__()
        self.model = cfg.model.deploy()
        self.postprocessor = cfg.postprocessor.deploy()

    def forward(self, images: torch.Tensor, original_sizes: torch.Tensor):
        outputs = self.model(images)
        return self.postprocessor(outputs, orig_target_sizes=original_sizes)


class ONNXDFINE:
    """Inference-only D-FINE running through onnxruntime.

    Mirrors DeployedDFINE's calling convention so the rest of the pipeline is
    unchanged: __call__(images, original_sizes) -> (labels, boxes, scores) as
    torch tensors (onnxruntime returns numpy arrays on CPU).

    Expected graph (see tools/deployment/export_onnx.py):
      inputs   "images" [N,3,H,W] fp32, "orig_target_sizes" [N,2] int64
      outputs  "labels", "boxes", "scores" (batch-first)
    """

    def __init__(self, onnx_path: Path, device: torch.device):
        import onnxruntime as ort

        self.device = device
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device.type == "cuda"
            else ["CPUExecutionProvider"]
        )
        try:
            self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        except (ValueError, RuntimeError):
            logger.warning(
                "Failed to create ONNX session with %s; falling back to CPU "
                "(is onnxruntime-gpu installed?)", providers,
            )
            self.session = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )

        inputs = self.session.get_inputs()
        if len(inputs) < 2:
            raise ValueError(
                f"Expected at least 2 ONNX inputs, got {len(inputs)}. Export D-FINE "
                "with inputs ['images', 'orig_target_sizes'] and outputs "
                "['labels', 'boxes', 'scores'] (see tools/deployment/export_onnx.py)."
            )
        by_input_name = {i.name: i for i in inputs}
        self.images_input = next(
            (k for k in by_input_name if "image" in k.lower()), inputs[0].name
        )
        self.sizes_input = next(
            (k for k in by_input_name if "orig" in k.lower() or "size" in k.lower()),
            inputs[1].name,
        )

        outputs = self.session.get_outputs()
        if len(outputs) < 3:
            raise ValueError(
                f"Expected at least 3 ONNX outputs, got {len(outputs)}. Export D-FINE "
                "with outputs ['labels', 'boxes', 'scores'] "
                "(see tools/deployment/export_onnx.py)."
            )
        self.output_names = [o.name for o in outputs]

    def __call__(self, images: torch.Tensor, original_sizes: torch.Tensor):
        input_feed = {
            self.images_input: images.cpu().numpy(),
            self.sizes_input: original_sizes.cpu().numpy(),
        }
        by_output_name = dict(
            zip(self.output_names, self.session.run(None, input_feed))
        )
        labels = next(v for k, v in by_output_name.items() if "label" in k.lower())
        boxes = next(v for k, v in by_output_name.items() if "box" in k.lower())
        scores = next(v for k, v in by_output_name.items() if "score" in k.lower())
        return (
            torch.as_tensor(labels),
            torch.as_tensor(boxes),
            torch.as_tensor(scores),
        )

def load_model(cfg: YAMLConfig, model_path: Path, device: torch.device, backend):
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    if backend == "onnx":
        model = ONNXDFINE(model_path, device)
    elif backend == "torch":
        checkpoint = torch.load(model_path, map_location="cpu")
        state = checkpoint["ema"]["module"] if checkpoint.get("ema") else checkpoint["model"]

        cfg.model.load_state_dict(state)
        model = DeployedDFINE(cfg).to(device).eval()
    else:
        raise ValueError(
            f"Backend {backend} not supported. Only onnx or torch supported only."
        )

    return model

# ----------------------------------------------------------------------
# Sliced inference + merge (HBB, powered by SAHI)
# ----------------------------------------------------------------------


class SahiDFineDetector:
    """Runs D-FINE over SAHI-sliced tiles and returns merged full-image detections.

    SAHI supplies the slice grid (``sahi.slicing.slice_image``), the per-tile
    shift to full-image coords (``ObjectPrediction.shift_amount`` +
    ``get_shifted_object_prediction()``) and the tile-merging postprocessors
    (``NMSPostprocess`` / ``NMMPostprocess``). Batching stays custom so a whole
    batch of tiles shares a single forward pass, and border crops are padded
    back to ``slice_size`` so every tile keeps the same native scale.
    """

    def __init__(
        self,
        model: nn.Module | ONNXDFINE,
        device: torch.device,
        input_size: tuple[int, int],
        slice_size: int,
        overlap_ratio: float,
        score_threshold: float,
        merge_iou_thr: float,
        batch_size: int,
        fp16: bool = False,
        min_area_ratio: float = 0.8,
        merge_method: str = "nms",
        class_agnostic: bool = False,
    ):
        if not 0 <= overlap_ratio < 1:
            raise ValueError("overlap_ratio must be in [0, 1)")
        if slice_size <= 0 or batch_size <= 0:
            raise ValueError("slice_size and batch_size must be positive")
        if not 0 <= score_threshold <= 1 or not 0 <= merge_iou_thr <= 1:
            raise ValueError("score_threshold and merge_iou_thr must be in [0, 1]")
        if merge_method not in ("nms", "nmm"):
            raise ValueError("merge_method must be 'nms' or 'nmm'")
        if not 0 <= min_area_ratio <= 1:
            raise ValueError("min_area_ratio must be in [0, 1]")

        self.model = model
        self.device = device
        self.input_size = input_size
        self.slice_size = slice_size
        self.overlap_ratio = overlap_ratio
        self.score_threshold = score_threshold
        self.merge_iou_thr = merge_iou_thr
        self.batch_size = batch_size
        self.min_area_ratio = min_area_ratio
        self.merge_method = merge_method
        self.class_agnostic = class_agnostic
        self.transform = T.Compose([T.Resize(input_size), T.ToTensor()])
        dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
        self.autocast = torch.autocast(
            device_type=device.type, dtype=dtype, enabled=fp16
        )
        # SAHI postprocessor that merges overlapping tile detections on the
        # full image (IoU match, matching the original NMS/NMM behavior).
        postprocess_cls = {"nms": NMSPostprocess, "nmm": NMMPostprocess}[merge_method]
        self.postprocess = postprocess_cls(
            match_threshold=merge_iou_thr,
            match_metric="IOU",
            class_agnostic=class_agnostic,
        )

    def _prepare_tile(self, tile: np.ndarray) -> torch.Tensor:
        """Pad a SAHI crop back to slice_size, then apply the input transform.

        SAHI crops edge tiles to the image bounds, so a tile can be smaller
        than slice_size when the image is smaller than one slice; pad it with
        white so every tile keeps the constant-size scale used at training.
        """
        tile_image = Image.fromarray(tile)
        if tile_image.size != (self.slice_size, self.slice_size):
            canvas = Image.new("RGB", (self.slice_size, self.slice_size), (255, 255, 255))
            canvas.paste(tile_image, (0, 0))
            tile_image = canvas
        return cast(torch.Tensor, self.transform(tile_image))

    def predict(self, image: Image.Image) -> list[Detection]:
        width, height = image.size
        sliced = slice_image(
            image=image,
            slice_height=self.slice_size,
            slice_width=self.slice_size,
            overlap_height_ratio=self.overlap_ratio,
            overlap_width_ratio=self.overlap_ratio,
            auto_slice_resolution=False,
            min_area_ratio=MIN_AREA_RATIO_DEFAULT,  # SAHI's ratio filters annotations, not tiles
            verbose=False,
        )

        # SAHI crops edge tiles to the image bounds, so each tile carries its
        # true in-image size; prune border tiles below min_area_ratio (the
        # origin tile is always kept so tiny images still get coverage).
        tiles, shifts, tile_sizes = [], [], []
        slice_area = float(self.slice_size * self.slice_size)
        for sliced_image in sliced.sliced_image_list:
            tw, th = sliced_image.coco_image.width, sliced_image.coco_image.height
            if (
                self.min_area_ratio > 0.0
                and sliced_image.starting_pixel != [0, 0]
                and (tw * th) / slice_area < self.min_area_ratio
            ):
                continue
            tiles.append(sliced_image.image)
            shifts.append(sliced_image.starting_pixel)
            tile_sizes.append((tw, th))

        # batched inference over tiles; boxes come back in this tile's pixel space
        shifted: list[ObjectPrediction] = []
        for start in range(0, len(tiles), self.batch_size):
            chunk = tiles[start: start + self.batch_size]
            chunk_shifts = shifts[start: start + self.batch_size]
            chunk_sizes = tile_sizes[start: start + self.batch_size]

            images = torch.stack([self._prepare_tile(t) for t in chunk]).to(self.device)
            original_sizes = torch.full(
                (len(chunk), 2), self.slice_size, dtype=torch.int64, device=self.device
            )

            with torch.inference_mode(), self.autocast:
                labels, boxes, scores = self.model(images, original_sizes)
            labels, boxes, scores = labels.cpu(), boxes.cpu(), scores.cpu()

            for (offset_x, offset_y), (tw, th), lab, bx, sc in zip(
                chunk_shifts, chunk_sizes, labels, boxes, scores
            ):
                keep = (sc >= self.score_threshold).numpy()
                if not keep.any():
                    continue
                for label, (x1, y1, x2, y2), score in zip(
                    lab[keep].tolist(),
                    bx[keep].numpy().tolist(),
                    sc[keep].numpy().tolist(),
                ):
                    # clip to the tile's in-image extent so detections on padded
                    # border pixels cannot overshoot the real image
                    x1, x2 = np.clip([x1, x2], 0, tw)
                    y1, y2 = np.clip([y1, y2], 0, th)
                    if x2 > x1 and y2 > y1:
                        shifted.append(
                            ObjectPrediction(
                                bbox=[float(x1), float(y1), float(x2), float(y2)],  # type: ignore[arg-type]
                                category_id=int(label),
                                score=float(score),
                                shift_amount=[int(offset_x), int(offset_y)],
                            )
                        )

        if not shifted:
            return []

        # SAHI shifts every tile prediction to full-image coords, then merges
        # them with the configured per-class NMS/NMM postprocessor.
        full_image_preds = [op.get_shifted_object_prediction() for op in shifted]
        merged = self.postprocess(full_image_preds)

        # final clip to image bounds + score sort (same guarantees as before)
        results: list[Detection] = []
        for op in merged:
            x1, y1, x2, y2 = op.bbox.to_xyxy()
            x1, x2 = np.clip([x1, x2], 0, width)
            y1, y2 = np.clip([y1, y2], 0, height)
            if x2 > x1 and y2 > y1:
                results.append(
                    Detection(
                        label=int(op.category.id),
                        xyxy=(float(x1), float(y1), float(x2), float(y2)),
                        score=float(op.score.value),
                    )
                )
        results.sort(key=lambda d: d.score, reverse=True)
        return results

# ----------------------------------------------------------------------
# COCO evaluation helpers
# ----------------------------------------------------------------------

def empty_coco_results(coco_gt: COCO) -> COCO:
    """COCO.loadRes([]) crashes, so construct a valid empty result set."""
    coco_dt = COCO()
    coco_dt.dataset = {
        "images": coco_gt.dataset["images"],
        "categories": coco_gt.dataset["categories"],
        "annotations": [],
    }
    coco_dt.createIndex()
    return coco_dt


def hbb_iou(box1, box2):
    ix1 = max(box1[0], box2[0])
    iy1 = max(box1[1], box2[1])
    ix2 = min(box1[2], box2[2])
    iy2 = min(box1[3], box2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (box1[2] - box1[0]) * (box1[3] - box1[1]) + \
            (box2[2] - box2[0]) * (box2[3] - box2[1]) - inter
    return inter / union if union > 0 else 0.0


def match_image(gts, detections: list[Detection], iou_thr: float):
    """Score-sorted greedy match of merged detections vs per-image gts.

    gts is a list of (category_id, xyxy). Returns (tp, fp, fn).
    Detections whose model label could not be mapped must be filtered out first.
    """
    preds = sorted(detections, key=lambda d: d.score, reverse=True)
    matched = [False] * len(gts)
    tp = fp = 0
    for det in preds:
        best_iou, best_gi = 0.0, -1
        for gi, (g_cat, g_box) in enumerate(gts):
            if matched[gi] or g_cat != det.label:
                continue
            iou = hbb_iou(det.xyxy, g_box)
            if iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_gi >= 0 and best_iou >= iou_thr:
            matched[best_gi] = True
            tp += 1
        else:
            fp += 1
    fn = len(gts) - sum(matched)
    return tp, fp, fn


def _f1(precision: float, recall: float) -> float:
    if np.isnan(precision) or np.isnan(recall) or precision + recall == 0:
        return float("nan")
    return 2 * precision * recall / (precision + recall)


def print_per_class_table(coco_eval: COCOeval_faster, coco_gt: COCO):
    print("\nPer-class metrics (area=all, max_dets=100):")
    precision = coco_eval.eval["precision"]  # [IoU, recall, class, area, max_dets]
    recall = coco_eval.eval["recall"]  # [IoU, class, area, max_dets]
    iou_thrs = coco_eval.params.iouThrs
    categories = coco_gt.loadCats(coco_eval.params.catIds)

    def iou_index(iou: float) -> int:
        return int(np.argmin(np.abs(iou_thrs - iou)))

    def precision_at(iou_idx: int, class_index: int) -> float:
        values = precision[iou_idx, :, class_index, 0, -1]
        values = values[values > -1]
        return float(values.mean()) if values.size else float("nan")

    def recall_at(iou_idx: int, class_index: int) -> float:
        value = recall[iou_idx, class_index, 0, -1]
        return float(value) if value > -1 else float("nan")

    header = (
        f"  {'category':<12} {'AP@[.5:.95]':>11} {'AP@.5':>8} {'AP@.75':>8} "
        f"{'Recall@.5':>11} {'F1@.5':>8} {'Recall@.75':>12} {'F1@.75':>8}"
    )
    print(header)
    per_class = {}
    i50, i75 = iou_index(0.5), iou_index(0.75)
    for class_index, category in enumerate(categories):
        values = precision[:, :, class_index, 0, -1]
        values = values[values > -1]
        ap = float(values.mean()) if values.size else float("nan")
        ap50 = precision_at(i50, class_index)
        ap75 = precision_at(i75, class_index)
        r50 = recall_at(i50, class_index)
        r75 = recall_at(i75, class_index)
        print(
            f"  {category['name']:<12} {ap:>11.4f} {ap50:>8.4f} {ap75:>8.4f} "
            f"{r50:>11.4f} {_f1(ap50, r50):>8.4f} "
            f"{r75:>12.4f} {_f1(ap75, r75):>8.4f}"
        )
        per_class[category["name"]] = {
            "ap": ap, "ap50": ap50, "ap75": ap75,
            "recall@0.5": r50, "f1@0.5": _f1(ap50, r50),
            "recall@0.75": r75, "f1@0.75": _f1(ap75, r75),
        }
    return per_class


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------

def evaluate(
    detector: SahiDFineDetector,
    image_dir: Path,
    annotation_file: Path,
    label_style: str,
    eval_iou_thr: float,
    vis_dir: Path | None,
    predictions_file: Path | None,
) -> dict:
    coco_gt = COCO(str(annotation_file))
    image_infos = coco_gt.loadImgs(sorted(coco_gt.getImgIds()))
    category_ids = sorted(coco_gt.getCatIds())
    if not image_infos or not category_ids:
        raise ValueError("The COCO file must contain at least one image and one category")
    if vis_dir is not None:
        vis_dir.mkdir(parents=True, exist_ok=True)

    results = []           # COCO-results entries
    per_image = []         # diagnostics: tp/fp/fn per image
    unknown_warned = set()
    total_gt = total_pred = tp = fp = fn = 0

    for number, info in enumerate(image_infos, start=1):
        image_path = image_dir / info["file_name"]
        if not image_path.is_file():
            # raise FileNotFoundError(f"COCO image not found: {image_path}")
            continue
        with Image.open(image_path) as opened_image:
            image = opened_image.convert("RGB")
        expected_size = (info.get("width"), info.get("height"))
        if None not in expected_size and image.size != expected_size:
            raise ValueError(
                f"Image size mismatch for {image_path}: file={image.size}, COCO={expected_size}"
            )

        # per-image ground truth as (category_id, xyxy)
        anns = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=info["id"]))
        gts = []
        for ann in anns:
            x, y, w, h = map(float, ann["bbox"])
            gts.append((int(ann["category_id"]), (x, y, x + w, y + h)))
        total_gt += len(gts)

        dets = detector.predict(image)
        total_pred += len(dets)

        # map model labels -> COCO category ids (unknown labels are skipped)
        mapped: list[Detection] = []
        for det in dets:
            cat_id = mscoco_label2category[int(det.label)]
            if cat_id is None:
                if det.label not in unknown_warned:
                    unknown_warned.add(det.label)
                    logger.warning(
                        "Image %s: model label %d has no COCO mapping; skipped "
                        "(check --label-style / --model-class-names)",
                        info["file_name"], det.label,
                    )
                continue
            mapped.append(Detection(label=cat_id, xyxy=det.xyxy, score=det.score))

        for det in mapped:
            x1, y1, x2, y2 = det.xyxy
            results.append({
                "image_id": int(info["id"]),
                "category_id": int(det.label),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": det.score,
            })

        img_tp, img_fp, img_fn = match_image(gts, mapped, eval_iou_thr)
        tp += img_tp
        fp += img_fp
        fn += img_fn
        per_image.append({
            "image": info["file_name"],
            "tp": img_tp, "fp": img_fp, "fn": img_fn,
            "num_pred": len(mapped), "num_gt": len(gts),
        })

        if vis_dir is not None:
            im = Image.open(image_path).convert("RGB")
            draw = ImageDraw.Draw(im)
            for g_cat, g_box in gts:
                draw.rectangle(g_box, outline=(255, 0, 0), width=3)  # gt red
            for det in mapped:
                if det.score >= detector.score_threshold:
                    draw.rectangle(det.xyxy, outline=(0, 255, 0), width=2)  # pred green
            im.save(vis_dir / info["file_name"])

        logger.info("Evaluated %d/%d: %s", number, len(image_infos), info["file_name"])

    if predictions_file is not None:
        predictions_file.parent.mkdir(parents=True, exist_ok=True)
        predictions_file.write_text(json.dumps(results), encoding="utf-8")
        logger.info("Saved predictions to %s", predictions_file)

    coco_dt = coco_gt.loadRes(results) if results else empty_coco_results(coco_gt)
    coco_eval = COCOeval_faster(coco_gt, coco_dt, iouType="bbox")
    coco_eval.params.imgIds = [info["id"] for info in image_infos]
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    per_class = print_per_class_table(coco_eval, coco_gt)

    stats = coco_eval.stats  # [mAP, AP50, AP75, ...]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = _f1(precision, recall)

    return {
        "images": len(image_infos),
        "slice_size": detector.slice_size,
        "overlap_ratio": detector.overlap_ratio,
        "input_size": [detector.input_size,detector.input_size],
        "score_thr": detector.score_threshold,
        "merge_iou_thr": detector.merge_iou_thr,
        "eval_iou_thr": eval_iou_thr,
        "label_style": label_style,
        "total_gt": total_gt,
        "total_pred": total_pred,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mAP": round(float(stats[0]), 4),
        "ap50": round(float(stats[1]), 4),
        "ap75": round(float(stats[2]), 4),
        "per_class_ap": {name: round(v["ap"], 4) for name, v in per_class.items()},
        "per_class": per_class,
        "per_image": per_image,
    }


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate sliced D-FINE inference on full COCO images."
    )
    parser.add_argument("-c", "--config", required=True, type=Path)
    parser.add_argument("-r", "--resume", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--backend", choices=["torch", "onnx"], required=True,
        help="Inference backend.",
    )
    parser.add_argument(
        "--input-size", type=int, default=1280,
        help="Square resize size for each tile. Defaults to the config's "
             "eval_spatial_size, then 1280.",
    )
    parser.add_argument("--slice-size", type=int, default=SLICE_SIZE_DEFAULT)
    parser.add_argument("--overlap-ratio", type=float, default=OVERLAP_RATIO_DEFAULT)
    parser.add_argument(
        "--score-thr", type=float, default=SCORE_THRESHOLD_DEFAULT,
        help="Keep this low (e.g. 0.001) for correct AP/recall curves.",
    )
    parser.add_argument(
        "--merge-iou-thr", type=float, default=MERGE_IOU_THR_DEFAULT,
        help="Class-wise NMS IoU used to merge overlapping tile detections.",
    )
    parser.add_argument(
        "--eval-iou-thr", type=float, default=SCORE_THRESHOLD_DEFAULT,
        help="IoU used for the per-image tp/fp/fn (diagnostic) matching.",
    )
    parser.add_argument(
        "--label-style", choices=["auto", "mscoco", "index", "category_id"],
        default="auto",
        help="How model labels map to COCO category ids (see build_label_mapper).",
    )
    parser.add_argument(
        "--model-class-names", type=str, default=None,
        help="Comma-separated class names for the 'index' style. Defaults to "
             "the built-in list.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64,
        help="Tiles per model call. Bigger batches speed up inference but use "
             "more GPU memory (tune 2-16 depending on your GPU).",
    )
    parser.add_argument(
        "--fp16", action="store_true",
        help="Run model forward under torch.autocast (fp16 on CUDA, bf16 on CPU).",
    )
    parser.add_argument("--top-k-worst", type=int, default=20)
    parser.add_argument("--save-preds", type=Path, default=None,
                        help="Dump predictions in COCO-results format.")
    parser.add_argument("--save-json", type=Path, default=None,
                        help="Dump the aggregated metrics JSON.")
    parser.add_argument("--vis-dir", type=Path, default=None,
                        help="Save annotated full images (gt red, preds green).")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = args.resume
    cfg = YAMLConfig(str(args.config), resume=str(checkpoint))
    model = load_model(cfg, checkpoint, device, args.backend)
    logger.info("Inference backend: %s", args.backend)
    detector = SahiDFineDetector(
        model=model,
        device=device,
        input_size=args.input_size,
        slice_size=args.slice_size,
        overlap_ratio=args.overlap_ratio,
        score_threshold=args.score_thr,
        merge_iou_thr=args.merge_iou_thr,
        batch_size=args.batch_size,
        fp16=args.fp16,
    )

    metrics = evaluate(
        detector=detector,
        image_dir=args.images,
        annotation_file=args.annotations,
        label_style=args.label_style,
        eval_iou_thr=args.eval_iou_thr,
        vis_dir=args.vis_dir,
        predictions_file=args.save_preds,
    )

    print("\nRESULT")
    for key in [
        "images", "slice_size", "overlap_ratio", "input_size",
        "score_thr", "merge_iou_thr", "eval_iou_thr",
        "total_gt", "total_pred", "tp", "fp", "fn",
    ]:
        print(f"{key}: {metrics[key]}")

    worst = sorted(
        metrics["per_image"], key=lambda r: (r["fn"], r["fp"]), reverse=True
    )[: args.top_k_worst]
    print("WORST_BY_FN")
    for row in worst:
        print(row["image"],
              f"tp={row['tp']}", f"fp={row['fp']}", f"fn={row['fn']}",
              f"pred={row['num_pred']}", f"gt={row['num_gt']}")

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"SAVED_JSON: {args.save_json}")


if __name__ == "__main__":
    main()
