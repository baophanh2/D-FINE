"""Unified sliced full-image evaluation for D-FINE (HBB, COCO).

Combines the best of its two predecessors:

* sliced_torch_full_image_eval.py:
    - official COCOeval metrics (mAP@[.5:.95], AP@.5, AP@.75)
    - batched tile inference under ``torch.inference_mode()``
    - config-driven ``eval_spatial_size`` fallback for the input size
    - predictions dump in COCO-results format + empty-result handling
    - per-class precision/recall/F1 table
* eval_coco_4msc_fullimage_pipeline.py:
    - dependency-free tiling + class-wise NMS merge (no SAHI required)
    - index / category-id label styles with auto-detection
    - per-image tp/fp/fn diagnostics + worst-by-FN ranking
    - result visualizations and a metrics JSON dump

Pipeline:
  1. Slice each full image into overlapping tiles (local generator).
  2. Run D-FINE on each tile (batched); boxes are in tile pixel space.
  3. Shift boxes back to full-image coords, clip, then class-wise NMS merge.
  4. Map model labels -> COCO category ids (auto / mscoco / index / category_id).
  5. Evaluate with the official COCO API.
  6. Report per-image tp/fp/fn at --eval-iou-thr and worst-by-FN.

Backends:
  - torch: -r points at a .pth checkpoint (default).
  - onnx: -r points at a .onnx file (auto-detected by extension, or force
    with --backend onnx). The graph must match tools/deployment/export_onnx.py:
    inputs "images" [N,3,H,W] and "orig_target_sizes" [N,2]; outputs
    "labels", "boxes", "scores".

Usage:
  CUDA_VISIBLE_DEVICES=7 python tools/inference/full_image_eval.py \
    -c ${CONFIG} \
    -r ${CHECKPOINT} \
    --images data/full_image_4msc/${version}/test/${image_type}/images \
    --annotations data/full_image_4msc/${version}/test/${image_type}/instances_annotations.json \
    --device cuda \
    --batch-size 8 \
    --save-preds output/full_image_predictions.json \
    --save-json output/full_image_metrics.json

  # same run, but with an ONNX model (-r points at the .onnx file)
  python tools/inference/eval_coco_4msc_full_image.py \
    -c ${CONFIG} -r weight/dfine_slim.onnx \
    --images <...> --annotations <...> --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from PIL import Image, ImageDraw
# from pycocotools.coco import COCO
# from pycocotools.cocoeval import COCOeval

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
MODEL_CLASS_NAMES = ["column", "girder", "beam", "post"]

INPUT_SIZE_DEFAULT = 1280   # match the size used at training
SLICE_SIZE_DEFAULT = 640
OVERLAP_RATIO_DEFAULT = 0.25
# Keep the score threshold low so the precision/recall curve is not truncated.
SCORE_THRESHOLD_DEFAULT = 0.001
MERGE_IOU_THR_DEFAULT = 0.2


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


def model_info_from_config(cfg: YAMLConfig) -> dict:
    """Non-model config facts the evaluator needs (shared by both backends)."""
    return {
        "remap_mscoco_category": bool(cfg.yaml_cfg.get("remap_mscoco_category", False)),
        "eval_spatial_size": cfg.yaml_cfg.get("eval_spatial_size"),
    }


def load_torch_model(config_path: Path, checkpoint_path: Path, device: torch.device):
    """Build the deployed torch (labels, boxes, scores) model + config info."""
    cfg = YAMLConfig(str(config_path), resume=str(checkpoint_path))
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint["ema"]["module"] if checkpoint.get("ema") else checkpoint["model"]
    cfg.model.load_state_dict(state)

    model = DeployedDFINE(cfg).to(device).eval()
    return model, model_info_from_config(cfg)


def load_onnx_model(config_path: Path, onnx_path: Path, device: torch.device):
    """Build the onnxruntime D-FINE model + config info. Mirrors load_torch_model."""
    cfg = YAMLConfig(str(config_path), resume=str(onnx_path))
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    model = ONNXDFINE(onnx_path, device)
    return model, model_info_from_config(cfg)


def resolve_backend(backend: str, resume: Path) -> str:
    """Resolve --backend auto: a .onnx resume path implies onnxruntime."""
    if backend != "auto":
        return backend
    return "onnx" if str(resume).lower().endswith(".onnx") else "torch"


# ----------------------------------------------------------------------
# Tiled inference + merge (HBB)
# ----------------------------------------------------------------------

def gen_tiles(width: int, height: int, slice_size: int, overlap_ratio: float):
    """Generate overlapping (x0, y0, x1, y1) tile coords that cover the image."""
    stride = max(round(slice_size * (1.0 - overlap_ratio)), 1)

    xs = list(range(0, max(width - slice_size, 0) + 1, stride))
    ys = list(range(0, max(height - slice_size, 0) + 1, stride))
    if not xs:
        xs = [0]
    if not ys:
        ys = [0]
    if xs[-1] != max(width - slice_size, 0):
        xs.append(max(width - slice_size, 0))
    if ys[-1] != max(height - slice_size, 0):
        ys.append(max(height - slice_size, 0))

    tiles = []
    for y0 in ys:
        for x0 in xs:
            x1 = min(x0 + slice_size, width)
            y1 = min(y0 + slice_size, height)
            tiles.append((x0, y0, x1, y1))
    return tiles


def shift_boxes_to_full_image(boxes: np.ndarray, x0: int, y0: int):
    shifted = boxes.copy()
    shifted[:, 0::2] += float(x0)
    shifted[:, 1::2] += float(y0)
    return shifted


def merge_detections(boxes, scores, labels, iou_thr: float):
    """Class-wise NMS over full-image detections (xyxy)."""
    if len(boxes) == 0:
        return boxes, scores, labels

    keep = []
    for cls in np.unique(labels):
        cls_mask = labels == cls
        idx = torchvision.ops.nms(
            torch.as_tensor(boxes[cls_mask], dtype=torch.float32),
            torch.as_tensor(scores[cls_mask], dtype=torch.float32),
            iou_threshold=iou_thr,
        ).numpy()
        keep.extend(np.flatnonzero(cls_mask)[idx])

    keep = np.asarray(keep)
    order = np.argsort(-scores[keep])
    keep = keep[order]
    return boxes[keep], scores[keep], labels[keep]


class SahiDFineDetector:
    """Runs D-FINE over overlapping tiles and returns merged full-image detections."""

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
    ):
        if not 0 <= overlap_ratio < 1:
            raise ValueError("overlap_ratio must be in [0, 1)")
        if slice_size <= 0 or batch_size <= 0:
            raise ValueError("slice_size and batch_size must be positive")
        if not 0 <= score_threshold <= 1 or not 0 <= merge_iou_thr <= 1:
            raise ValueError("score_threshold and merge_iou_thr must be in [0, 1]")

        self.model = model
        self.device = device
        self.input_size = input_size
        self.slice_size = slice_size
        self.overlap_ratio = overlap_ratio
        self.score_threshold = score_threshold
        self.merge_iou_thr = merge_iou_thr
        self.batch_size = batch_size
        self.transform = T.Compose([T.Resize(input_size), T.ToTensor()])
        dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
        self.autocast = torch.autocast(
            device_type=device.type, dtype=dtype, enabled=fp16
        )

    def predict(self, image: Image.Image) -> list[Detection]:
        width, height = image.size
        tiles = gen_tiles(width, height, self.slice_size, self.overlap_ratio)
        detections: list[Detection] = []

        for start in range(0, len(tiles), self.batch_size):
            chunk = tiles[start: start + self.batch_size]
            tensors, sizes, offsets = [], [], []

            for x0, y0, x1, y1 in chunk:
                tile = image.crop((x0, y0, x1, y1))
                tw, th = tile.size
                tensors.append(self.transform(tile))
                sizes.append((tw, th))
                offsets.append((x0, y0))

            images = torch.stack(tensors).to(self.device)
            original_sizes = torch.tensor(sizes, dtype=torch.int64, device=self.device)

            with torch.inference_mode(), self.autocast:
                labels, boxes, scores = self.model(images, original_sizes)
            labels, boxes, scores = labels.cpu(), boxes.cpu(), scores.cpu()

            for (offset_x, offset_y), (tw, th), lab, bx, sc in zip(
                offsets, sizes, labels, boxes, scores
            ):
                keep = sc >= self.score_threshold
                if not torch.any(keep):
                    continue
                keep = keep.numpy()
                lab = lab[keep].tolist()
                bx = bx[keep].numpy()
                sc = sc[keep].numpy()

                # boxes are already in this tile's true pixel space; clip + shift.
                bx[:, 0::2] = np.clip(bx[:, 0::2], 0, tw)
                bx[:, 1::2] = np.clip(bx[:, 1::2], 0, th)
                bx = shift_boxes_to_full_image(bx, offset_x, offset_y)

                for label, (x1, y1, x2, y2), score in zip(lab, bx.tolist(), sc.tolist()):
                    if x2 > x1 and y2 > y1:
                        detections.append(
                            Detection(label=int(label), xyxy=(x1, y1, x2, y2), score=float(score))
                        )

        if not detections:
            return []

        # class-wise NMS merge over the full image
        boxes = np.asarray([d.xyxy for d in detections], dtype=np.float32)
        scores = np.asarray([d.score for d in detections], dtype=np.float32)
        labels = np.asarray([d.label for d in detections], dtype=np.int64)
        boxes, scores, labels = merge_detections(
            boxes, scores, labels, iou_thr=self.merge_iou_thr
        )

        # final clip to image bounds (merge is per-image and self.merge_iou_thr
        # has already been applied; clip guards against edge overshoot)
        merged: list[Detection] = []
        for label, score, (x1, y1, x2, y2) in zip(
            labels.tolist(), scores.tolist(), boxes.tolist()
        ):
            x1, x2 = np.clip([x1, x2], 0, width)
            y1, y2 = np.clip([y1, y2], 0, height)
            if x2 > x1 and y2 > y1:
                merged.append(Detection(label=int(label), xyxy=(float(x1), float(y1), float(x2), float(y2)), score=float(score)))
        return merged


# ----------------------------------------------------------------------
# Label mapping
# ----------------------------------------------------------------------

def build_label_mapper(label_style: str, coco: COCO, remap_mscoco_category: bool):
    """Return a fn(model_label) -> COCO category id (or None for unknown).

    * "mscoco": D-FINE class index -> MS-COCO category id via
      ``mscoco_label2category`` (standard 80-class models).
    * "index": class index -> class name (MODEL_CLASS_NAMES) -> COCO category id.
    * "category_id": model labels already ARE COCO category ids.
    * "auto": mscoco if the config remaps; else index if the class names match
      the annotation's category names; else category_id.
    """
    categories = coco.loadCats(coco.getCatIds())
    category_id_set = {int(c["id"]) for c in categories}
    name_to_id = {c["name"]: int(c["id"]) for c in categories}

    if label_style == "auto":
        if remap_mscoco_category:
            label_style = "mscoco"
        elif all(name in name_to_id for name in MODEL_CLASS_NAMES):
            label_style = "index"
        else:
            label_style = "category_id"
        logger.info("Resolved label style to '%s'", label_style)

    if label_style == "mscoco":
        def mapper(label: int):
            try:
                return mscoco_label2category[int(label)]
            except (KeyError, IndexError, TypeError):
                return None
        return mapper

    if label_style == "index":
        missing = [n for n in MODEL_CLASS_NAMES if n not in name_to_id]
        if missing:
            raise ValueError(
                f"Classes missing from COCO categories: {missing}\n"
                "Fix --model-class-names or use --label-style category_id."
            )
        label_to_id = {
            i: name_to_id[name] for i, name in enumerate(MODEL_CLASS_NAMES)
        }

        def mapper(label: int):
            return label_to_id.get(int(label))
        return mapper

    # category_id
    def mapper(label: int):
        return int(label) if int(label) in category_id_set else None
    return mapper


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
    model_info: dict,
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

    mapper = build_label_mapper(label_style, coco_gt, model_info["remap_mscoco_category"])
    if vis_dir is not None:
        vis_dir.mkdir(parents=True, exist_ok=True)

    results = []           # COCO-results entries
    per_image = []         # diagnostics: tp/fp/fn per image
    unknown_warned = set()
    total_gt = total_pred = tp = fp = fn = 0

    for number, info in enumerate(image_infos, start=1):
        image_path = image_dir / info["file_name"]
        if not image_path.is_file():
            raise FileNotFoundError(f"COCO image not found: {image_path}")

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
            cat_id = mapper(det.label)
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
        "input_size": list(detector.input_size),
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
        "--backend", choices=["auto", "torch", "onnx"], default="auto",
        help="Inference backend. 'auto' picks onnx when --resume ends in .onnx.",
    )
    parser.add_argument(
        "--input-size", type=int, default=None,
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
        "--eval-iou-thr", type=float, default=0.5,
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


def resolve_input_size(args_input_size: int | None, eval_spatial_size) -> tuple[int, int]:
    if args_input_size is not None:
        return (args_input_size, args_input_size)
    if isinstance(eval_spatial_size, (list, tuple)) and len(eval_spatial_size) == 2:
        return int(eval_spatial_size[0]), int(eval_spatial_size[1])
    return (INPUT_SIZE_DEFAULT, INPUT_SIZE_DEFAULT)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    if args.model_class_names is not None:
        names = [n.strip() for n in args.model_class_names.split(",") if n.strip()]
        if not names:
            raise ValueError("--model-class-names must contain at least one name")
        MODEL_CLASS_NAMES[:] = names

    backend = resolve_backend(args.backend, args.resume)
    if backend == "onnx":
        model, model_info = load_onnx_model(args.config, args.resume, device)
    else:
        model, model_info = load_torch_model(args.config, args.resume, device)
    logger.info("Inference backend: %s", backend)
    input_size = resolve_input_size(args.input_size, model_info["eval_spatial_size"])

    detector = SahiDFineDetector(
        model=model,
        device=device,
        input_size=input_size,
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
        model_info=model_info,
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
