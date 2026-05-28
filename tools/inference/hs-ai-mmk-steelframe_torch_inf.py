"""
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
Integrated with SAHI Sliced Inference & Merging.
**Includes Comprehensive Logging**
"""

import os
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
import logging
from PIL import Image, ImageDraw, ImageFont
from dataclasses import dataclass
from typing import List, Tuple

# SAHI Imports
from sahi.slicing import slice_image
from sahi.prediction import ObjectPrediction
from sahi.postprocess.combine import (
    GreedyNMMPostprocess,
    NMMPostprocess,
    NMSPostprocess,
)

# Optional: adjust sys.path for your specific project structure
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
try:
    from src.core import YAMLConfig
except ImportError:
    pass # Placeholder if running outside the original DFINE repo structure

# ==========================================
# Logging Configuration
# ==========================================
# Change to logging.INFO if you want less terminal spam, 
# or logging.DEBUG for full step-by-step visibility.
logging.basicConfig(
    level=logging.DEBUG, 
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("DFineSlicer")

# ==========================================
# Configuration & Constants
# ==========================================

INPUT_SIZE = 1280
CLASS_NAMES = ['column', 'girder', 'beam']

CLASS_COLORS = {
    0: (255, 0, 0),    # Red
    1: (0, 255, 0),    # Green
    2: (0, 0, 255)     # Blue
}

@dataclass
class LabeledBox:
    """Standardized bounding box data structure."""
    label: int
    x: float
    y: float
    width: float
    height: float
    score: float

@dataclass(frozen=True)
class SlicingConfig:
    """Configuration for SAHI slicing and post-processing."""
    WINDOW_WIDTH: int = 1280
    WINDOW_HEIGHT: int = 1280
    OVERLAP_RATIO: float = 0.25
    MIN_AREA_RATIO: float = 0.75
    
    # Merge strategy: NMS removes overlaps based on IoU. 
    # NMM (Non-Max Merging) averages overlapping boxes together for smoother results.
    POSTPROCESS_NAME: str = "GREEDYNMM"  
    POSTPROCESS_MATCH_METRIC: str = "IOU"
    POSTPROCESS_MATCH_THRESHOLD: float = 0.2
    POSTPROCESS_CLASS_AGNOSTIC: bool = True
    
    CONFIDENCE_THRESHOLD: float = 0.4


# ==========================================
# Post-Processing Engine (The Merger)
# ==========================================

class LabeledBoxPostProcessor:
    """SAHI-based custom post-processor to merge sliced bounding boxes."""
    def __init__(self):
        assert SlicingConfig.POSTPROCESS_NAME in ["GREEDYNMM", "NMM", "NMS"]
        self.POSTPROCESS_NAME_TO_CLASS = {
            "GREEDYNMM": GreedyNMMPostprocess,
            "NMM": NMMPostprocess,
            "NMS": NMSPostprocess,
        }
        self.post_processor = self.POSTPROCESS_NAME_TO_CLASS[SlicingConfig.POSTPROCESS_NAME](
            match_threshold=SlicingConfig.POSTPROCESS_MATCH_THRESHOLD,
            match_metric=SlicingConfig.POSTPROCESS_MATCH_METRIC,
            class_agnostic=SlicingConfig.POSTPROCESS_CLASS_AGNOSTIC,
        )

    def prepare(self, bboxes: List[LabeledBox]) -> List[ObjectPrediction]:
        return [
            ObjectPrediction(
                bbox=[float(v) for v in [b.x, b.y, b.x + b.width, b.y + b.height]],
                category_id=b.label,
                segmentation=None,
                score=b.score,
            ) for b in bboxes
        ]

    def post_process(self, predictions: List[ObjectPrediction]) -> List[LabeledBox]:
        return [
            LabeledBox(
                x=obj.bbox.to_xywh()[0],
                y=obj.bbox.to_xywh()[1],
                width=obj.bbox.to_xywh()[2],
                height=obj.bbox.to_xywh()[3],
                label=obj.category.id,
                score=obj.score.value,
            ) for obj in predictions
        ]

    def __call__(self, labeled_bboxes: List[LabeledBox]) -> List[LabeledBox]:
        if not labeled_bboxes:
            logger.warning("Merge pipeline received 0 boxes. Skipping merge.")
            return []
            
        logger.info("--- MERGE PIPELINE INITIATED ---")
        logger.info(f"Strategy: {SlicingConfig.POSTPROCESS_NAME}")
        logger.info(f"Metric: {SlicingConfig.POSTPROCESS_MATCH_METRIC} @ Threshold: {SlicingConfig.POSTPROCESS_MATCH_THRESHOLD}")
        logger.info(f"Total overlapping boxes entering merge: {len(labeled_bboxes)}")

        # 1. Convert to SAHI objects
        output = self.prepare(labeled_bboxes)
        
        # 2. Perform the actual merge (NMS / NMM)
        output = self.post_processor(output)
        
        # 3. Convert back to standard LabeledBox
        output = self.post_process(output)
        
        logger.info(f"Total boxes remaining after merge:  {len(output)}")
        logger.info(f"Duplicate boxes removed:          {len(labeled_bboxes) - len(output)}")
        logger.info("--------------------------------")
        return output


# ==========================================
# Core Sliced Detector
# ==========================================

class SlicedDFINEDetector:
    """Handles image slicing, batched inference on patches, and coordinate mapping."""
    def __init__(self, model: nn.Module, device: str, batch_size: int = 8):
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.postprocessor = LabeledBoxPostProcessor()
        
        self.transforms = T.Compose([
            T.Resize((INPUT_SIZE, INPUT_SIZE)),
            T.ToTensor(),
        ])

    def detect(self, image: Image.Image) -> List[LabeledBox]:
        logger.info(f"Starting detection on new image (Size: {image.size[0]}x{image.size[1]})")
        
        # 1. Slice the image
        slices = slice_image(
            image=image,
            slice_height=SlicingConfig.WINDOW_HEIGHT,
            slice_width=SlicingConfig.WINDOW_WIDTH,
            overlap_height_ratio=SlicingConfig.OVERLAP_RATIO,
            overlap_width_ratio=SlicingConfig.OVERLAP_RATIO,
            min_area_ratio=SlicingConfig.MIN_AREA_RATIO,
        )
        
        logger.info(f"Sliced image into {len(slices)} overlapping patches "
                    f"({SlicingConfig.WINDOW_WIDTH}x{SlicingConfig.WINDOW_HEIGHT}, Overlap: {SlicingConfig.OVERLAP_RATIO*100}%)")
        
        all_detected_boxes = []

        # 2. Process patches in batches
        for i in range(0, len(slices), self.batch_size):
            batch_slices = slices[i : i + self.batch_size]
            batch_tensors = []
            starting_pixels = []

            for slice_data in batch_slices:
                patch = slice_data["image"][..., :3] 
                w, h, _ = patch.shape
                
                pad_width = [(0, SlicingConfig.WINDOW_WIDTH - w), (0, SlicingConfig.WINDOW_HEIGHT - h), (0, 0)]
                padded_patch = np.pad(patch, pad_width, mode="constant", constant_values=255)
                
                patch_pil = Image.fromarray(padded_patch)
                batch_tensors.append(self.transforms(patch_pil))
                starting_pixels.append(slice_data["starting_pixel"])

            im_data = torch.stack(batch_tensors).to(self.device)
            orig_sizes = torch.tensor([[SlicingConfig.WINDOW_WIDTH, SlicingConfig.WINDOW_HEIGHT]] * len(batch_slices)).to(self.device)

            logger.debug(f"Running model inference on batch {i // self.batch_size + 1} (Size: {len(batch_slices)} patches)...")
            
            with torch.no_grad():
                labels, boxes, scores = self.model(im_data, orig_sizes)

            # 3. Filter and Shift coordinates to global image space
            for j in range(len(batch_slices)):
                patch_idx = i + j
                sx, sy = starting_pixels[j]
                
                b_labels = labels[j]
                b_boxes = boxes[j]
                b_scores = scores[j]

                # Filter by confidence
                valid_mask = b_scores > SlicingConfig.CONFIDENCE_THRESHOLD
                v_labels, v_boxes, v_scores = b_labels[valid_mask], b_boxes[valid_mask], b_scores[valid_mask]

                logger.debug(f"  -> Patch {patch_idx} [Shift X:{sx}, Y:{sy}]: "
                             f"Model returned {len(b_labels)} raw boxes. "
                             f"Filtered to {len(v_labels)} valid boxes (Score > {SlicingConfig.CONFIDENCE_THRESHOLD}).")

                for lbl, box, scr in zip(v_labels, v_boxes, v_scores):
                    x1, y1, x2, y2 = box[0].item(), box[1].item(), box[2].item(), box[3].item()
                    all_detected_boxes.append(
                        LabeledBox(
                            label=int(lbl.item()),
                            x=x1 + sx,  # Shifting back to global X
                            y=y1 + sy,  # Shifting back to global Y
                            width=x2 - x1,
                            height=y2 - y1,
                            score=float(scr.item()),
                        )
                    )

        # 4. Merge overlapping boxes from different patches
        merged_boxes = self.postprocessor(all_detected_boxes)
        return merged_boxes


# ==========================================
# Visualization Logic (Truncated for brevity, identical to previous)
# ==========================================
def draw_merged_results(im_pil: Image.Image, boxes: List[LabeledBox], output_dir: str = None, file_name: str = None):
    img = np.array(im_pil)
    DIM_VALUE = 120 
    dimmed_img = np.clip(img.astype(np.int16) - DIM_VALUE, 0, 255).astype(np.uint8)
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    
    for b in boxes:
        x1, y1 = int(b.x), int(b.y)
        x2, y2 = int(b.x + b.width), int(b.y + b.height)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        
    base_vis = np.where(mask[..., None] == 255, img, dimmed_img)
    overlay = base_vis.copy()
    
    for b in boxes:
        x1, y1 = int(b.x), int(b.y)
        x2, y2 = int(b.x + b.width), int(b.y + b.height)
        color = CLASS_COLORS.get(b.label, (128, 128, 128)) 
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        
    blended = cv2.addWeighted(overlay, 0.6, base_vis, 0.4, 0)
    final_im = Image.fromarray(blended)

    if output_dir is not None:
        safe_name = file_name if file_name else os.path.basename(getattr(im_pil, "filename", "output.jpg"))
        os.makedirs(output_dir, exist_ok=True)
        final_path = os.path.join(output_dir, safe_name)
        final_im.save(final_path)
        logger.info(f"Saved visual result to: {final_path}")


def process_image(detector: SlicedDFINEDetector, file_path: str, output_dir: str):
    orig_file_name = os.path.basename(file_path)
    im_pil = Image.open(file_path).convert("RGB")
    merged_boxes = detector.detect(im_pil)
    draw_merged_results(im_pil, merged_boxes, output_dir=output_dir, file_name=orig_file_name)
def process_folder(detector: SlicedDFINEDetector, folder_path: str, output_dir: str):
    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")
    os.makedirs(output_dir, exist_ok=True)
    
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_extensions)]
    if not image_files:
        logger.error(f"No valid images found in directory: {folder_path}")
        return

    logger.info(f"Found {len(image_files)} images. Starting sliced inference...")
    
    for count, file_name in enumerate(image_files, 1):
        file_path = os.path.join(folder_path, file_name)
        im_pil = Image.open(file_path).convert("RGB")
        
        merged_boxes = detector.detect(im_pil)
        draw_merged_results(im_pil, merged_boxes, output_dir=output_dir, file_name=file_name)
        
        logger.info(f"Processed {count}/{len(image_files)} images...")
            
    logger.info(f"Folder processing complete. Results saved to '{output_dir}'.")
# ==========================================
# Main Execution Entry
# ==========================================
def main(args):
    # Setup mock/real model logic based on arguments
    # (Leaving your original loading logic intact)
    try:
        cfg = YAMLConfig(args.config, resume=args.resume)
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        checkpoint = torch.load(args.resume, map_location="cpu")
        state = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
        cfg.model.load_state_dict(state)

        class ModelWrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = cfg.model.deploy()
                self.postprocessor = cfg.postprocessor.deploy()

            def forward(self, images, orig_target_sizes):
                outputs = self.model(images)
                outputs = self.postprocessor(outputs, orig_target_sizes)
                return outputs

        model = ModelWrapper().to(args.device)
    except Exception as e:
        logger.error(f"Failed to load model from config/weights: {e}")
        sys.exit(1)

    model.eval()
    detector = SlicedDFINEDetector(model, args.device, batch_size=args.batch_size)

    file_path = args.input

    if os.path.isdir(file_path):
        process_folder(detector, file_path, args.output_dir)
        logger.info("Folder processing complete")
    elif os.path.splitext(file_path)[-1].lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
        process_image(detector, file_path, args.output_dir)
        logger.info("Image processing complete.")
    else: 
        logger.error("Please provide a valide input path")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, required=True)
    parser.add_argument("-i", "--input", type=str, required=True)
    parser.add_argument("-d", "--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("-b", "--batch_size", type=int, default=8)
    args = parser.parse_args()
    main(args)