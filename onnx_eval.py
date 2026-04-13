import os
import json
import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

from src.solver.validator import Validator,scale_boxes
from src.data import CocoEvaluator
from src.data.dataset import mscoco_category2label
from src.misc import MetricLogger, SmoothedValue, dist_utils, save_samples
from src.zoo.dfine.postprocessor import DFINEPostProcessor
from src.core import YAMLConfig, yaml_utils
from src.solver import TASKS
def preprocess_image(image_path, input_size=(640, 640)):
    """Prepares the image exactly as D-FINE expects."""
    img = cv2.imread(image_path)
    original_height, original_width = img.shape[:2]
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, input_size)
    
    img_normalized = img_resized.astype(np.float32) / 255.0
    
    # Apply Standard ImageNet Mean & Std
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_normalized = (img_normalized - mean) / std
    
    img_chw = np.transpose(img_normalized, (2, 0, 1))
    img_tensor = np.expand_dims(img_chw, axis=0)
    
    return img_tensor, original_width, original_height

def evaluate_dfine_onnx(onnx_path, val_json_path, val_img_dir, output_json="results.json"):
    print("Loading COCO annotations...")
    coco_gt = COCO(val_json_path)
    image_ids = coco_gt.getImgIds()
    
    # Bulletproof mapping: Preserve the exact order of categories from the JSON.
    # PyTorch class 0 corresponds to the 1st category, class 1 to the 2nd, etc.
    dataset_cats = coco_gt.dataset.get('categories', [])
    coco_id_mapping = {i: cat['id'] for i, cat in enumerate(dataset_cats)}
    
    print(f"Loading ONNX model from {onnx_path}...")
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(onnx_path, providers=providers)
    
    input_nodes = session.get_inputs()
    input_names = [inp.name for inp in input_nodes]
    
    image_input = next((inp for inp in input_nodes if inp.name in ['images', 'image']), input_nodes[0])
    image_input_name = image_input.name
    # ONNX shape is usually [N, C, H, W] -> input_size is (W, H)
    input_size = (image_input.shape[3], image_input.shape[2]) 
    
    results = []
    
    print("Running inference...")
    for img_id in tqdm(image_ids):
        img_info = coco_gt.loadImgs(img_id)[0]
        img_path = os.path.join(val_img_dir, img_info['file_name'])
        
        input_tensor, orig_w, orig_h = preprocess_image(img_path, input_size)
        ort_inputs = {image_input_name: input_tensor}
        
        # --- FIX: Pass [width, height] so repeat(1,2) creates [w, h, w, h] ---
        if 'orig_target_sizes' in input_names:
            target_inp = next(inp for inp in input_nodes if inp.name == 'orig_target_sizes')
            dtype = np.int64 if 'int64' in target_inp.type else np.int32
            ort_inputs['orig_target_sizes'] = np.array([[orig_w, orig_h]], dtype=dtype)

        outputs = session.run(None, ort_inputs)
        
        labels = outputs[0][0] 
        boxes = outputs[1][0]
        scores = outputs[2][0]
        
        for label, box, score in zip(labels, boxes, scores):
            if score < 0.001: 
                continue
                
            x1, y1, x2, y2 = box
            
            bbox_w = float(x2 - x1)
            bbox_h = float(y2 - y1)
            bbox_x = float(x1)
            bbox_y = float(y1)
            
            coco_cat_id = coco_id_mapping.get(int(label), int(label))
            
            results.append({
                "image_id": img_id,
                "category_id": coco_cat_id,
                "bbox": [bbox_x, bbox_y, bbox_w, bbox_h],
                "score": float(score)
            })

    print(f"\nSaving results to {output_json}...")
    with open(output_json, 'w') as f:
        json.dump(results, f)
        
    if len(results) == 0:
        print("No predictions generated. Check model outputs.")
        return
        
    print("\nRunning standard COCO Evaluation...")
    coco_dt = coco_gt.loadRes(output_json)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

def run_custom_evaluation(gt_path: str = "/home/bao.phan/workspace/D-FINE/dataset/train_val/annotations/val_instances.json", 
                          dt_path: str = "results.json"
                          ):
    print("Loading Ground Truth and Predictions...")
    coco_gt = COCO(gt_path)
    coco_dt = coco_gt.loadRes(dt_path)
    
    # 1. Filter specifically for your structural categories
    target_categories = ["column", "girder", "beam"]
    cat_ids = coco_gt.getCatIds(catNms=target_categories)
    
    if not cat_ids:
        print(f"Warning: Could not find categories {target_categories} in your ground truth JSON.")
        # Fallback to all categories if exact names don't match
        cat_ids = coco_gt.getCatIds() 

    # ==========================================
    # TASK 1: DETECTION (IoU = 0.5)
    # ==========================================
    print("\n" + "="*50)
    print(" TASK 1: DETECTION EVALUATION (IoU=0.50)")
    print("="*50)
    
    eval_det = COCOeval(coco_gt, coco_dt, 'bbox')
    
    # Override standard thresholds
    eval_det.params.iouThrs = np.array([0.50])
    eval_det.params.catIds = cat_ids
    
    # If single_class_evaluation means evaluating them independently, 
    # COCO does this by default and averages.
    
    eval_det.evaluate()
    eval_det.accumulate()
    eval_det.summarize()
    
    # Print per-class AP for Detection
    print("\nPer-Class AP @ IoU=0.50:")
    for i, cat_id in enumerate(cat_ids):
        cat_name = coco_gt.loadCats(cat_id)[0]['name']
        # Precision array shape: [T, R, K, A, M] -> [iou, recall, category, area, maxDets]
        precision = eval_det.eval['precision'][0, :, i, 0, 2] 
        valid_p = precision[precision > -1]
        ap = np.mean(valid_p) if len(valid_p) > 0 else 0.0
        print(f"  - {cat_name}: {ap:.3f}")

    # ==========================================
    # TASK 2: RECOGNITION (IoU = 0.05)
    # ==========================================
    print("\n" + "="*50)
    print(" TASK 2: RECOGNITION EVALUATION (IoU=0.05)")
    print("="*50)
    
    eval_rec = COCOeval(coco_gt, coco_dt, 'bbox')
    
    # Override standard thresholds for ultra-loose matching
    eval_rec.params.iouThrs = np.array([0.05])
    eval_rec.params.catIds = cat_ids
    
    eval_rec.evaluate()
    eval_rec.accumulate()
    eval_rec.summarize()
    
    # Print per-class AP for Recognition
    print("\nPer-Class AP @ IoU=0.05:")
    for i, cat_id in enumerate(cat_ids):
        cat_name = coco_gt.loadCats(cat_id)[0]['name']
        precision = eval_rec.eval['precision'][0, :, i, 0, 2]
        valid_p = precision[precision > -1]
        ap = np.mean(valid_p) if len(valid_p) > 0 else 0.0
        print(f"  - {cat_name}: {ap:.3f}")

def main(args) -> None: 

    cfg = YAMLConfig(args.config, resume=args.resume) 

    if args.resume:
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    solver = TASKS[cfg.yaml_cfg["task"]](cfg)

    
    solver.val_onnx(ONNX_MODEL_PATH)
    solver.val()



if __name__ == "__main__":
    import argparse
    ONNX_MODEL_PATH = "/home/bao.phan/workspace/D-FINE/weight/onnx/dfine_slim.onnx"
    VAL_JSON_PATH = "/home/bao.phan/workspace/D-FINE/dataset/train_val/annotations/val_instances.json"
    VAL_IMG_DIR = "/home/bao.phan/workspace/D-FINE/dataset/train_val/val2017"
    
    # evaluate_dfine_onnx(ONNX_MODEL_PATH, VAL_JSON_PATH, VAL_IMG_DIR)

    # run_custom_evaluation()
    # test_stats, coco_evaluator = evaluate_onnx(ONNX_MODEL_PATH,DFINEPostProcessor)
    parser = argparse.ArgumentParser()   
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, help="resume from checkpoint")
    args = parser.parse_args()
    main(args)

