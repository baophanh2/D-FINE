"""
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import argparse
import os
import subprocess
import sys
import time

import fiftyone as fo
import fiftyone.core.fields as fof
import fiftyone.core.labels as fol
import fiftyone.core.models as fom
import torch
import torchvision.transforms as transforms
import tqdm
from fiftyone import ViewField as F
from PIL import Image

from src.core import YAMLConfig

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))


def kill_existing_mongod():
    try:
        result = subprocess.run(["ps", "aux"], stdout=subprocess.PIPE)
        processes = result.stdout.decode("utf-8").splitlines()

        for process in processes:
            if "mongod" in process and "--dbpath" in process:
                # find mongod PID
                pid = int(process.split()[1])
                print(f"Killing existing mongod process with PID: {pid}")
                # kill mongod session
                os.kill(pid, 9)
    except Exception as e:
        print(f"Error occurred while killing mongod: {e}")


kill_existing_mongod()

# Modified your label map as per your script
label_map = {
    3: "column", 
    2: "girder", 
    25: "beam"
}

class CustomModel(fom.Model):
    def __init__(self, cfg):
        super().__init__()
        self.model = cfg.model.eval().cuda()
        self.postprocessor = cfg.postprocessor.eval().cuda()
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize((640, 640)),  # Resize to the size expected by your model
            ]
        )

    @property
    def media_type(self):
        return "image"

    @property
    def has_logits(self):
        return False

    @property
    def has_embeddings(self):
        return False

    @property
    def ragged_batches(self):
        return False

    @property
    def transforms(self):
        return None

    @property
    def preprocess(self):
        return True

    @preprocess.setter
    def preprocess(self, value):
        pass

    def _convert_predictions(self, predictions):
        class_labels, bboxes, scores = (
            predictions[0]["labels"],
            predictions[0]["boxes"],
            predictions[0]["scores"],
        )

        detections = []
        for label, bbox, score in zip(class_labels, bboxes, scores):
            # Ensure label exists in map to avoid KeyError
            label_id = label.item()
            if label_id not in label_map:
                continue

            detection = fol.Detection(
                label=label_map[label_id],
                bounding_box=[
                    bbox[0] / 640,  # Normalized coordinates
                    bbox[1] / 640,
                    (bbox[2] - bbox[0]) / 640,
                    (bbox[3] - bbox[1]) / 640,
                ],
                confidence=score,
            )
            detections.append(detection)

        return fol.Detections(detections=detections)

    def predict(self, image):
        image = Image.fromarray(image).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).cuda()
        outputs = self.model(image_tensor)
        orig_target_sizes = torch.tensor([[640, 640]]).cuda()
        predictions = self.postprocessor(outputs, orig_target_sizes)
        return self._convert_predictions(predictions)

    def predict_all(self, images):
        image_tensors = []
        for image in images:
            image = Image.fromarray(image)
            image_tensor = self.transform(image)
            image_tensors.append(image_tensor)
        image_tensors = torch.stack(image_tensors).cuda()
        outputs = self.model(image_tensors)
        orig_target_sizes = torch.tensor([[640, 640] for image in images]).cuda()
        predictions = self.postprocessor(outputs, orig_target_sizes)
        converted_predictions = [self._convert_predictions(pred) for pred in predictions]

        return converted_predictions


def load_custom_dataset(dataset_dir, dataset_name):
    """Helper function to load or retrieve the custom dataset."""
    if fo.dataset_exists(dataset_name):
        print(f"Dataset '{dataset_name}' already exists. Loading from database...")
        return fo.load_dataset(dataset_name)
    
    print(f"Importing custom dataset from {dataset_dir}...")
    # Assumes COCO format. If your dataset is YOLO or VOC, change dataset_type accordingly.
    # e.g., dataset_type=fo.types.YOLOv5Dataset
    dataset = fo.Dataset.from_dir(
        dataset_dir=dataset_dir,
        dataset_type=fo.types.COCODetectionDataset,
        name=dataset_name,
        label_field="ground_truth", 
    )
    dataset.persistent = True
    return dataset


def main(args):
    if not args.dataset_dir:
        raise ValueError("Please provide the path to your dataset using --dataset_dir")

    try:
        # 1. Load Dataset
        dataset = load_custom_dataset(args.dataset_dir, args.dataset_name)
        session = fo.launch_app(dataset)

        # 2. Check if we have cached prediction views
        if os.path.exists("saved_predictions_view") and os.path.exists("saved_filtered_view"):
            print("Loading saved predictions and filtered views...")
            predictions_view = fo.Dataset.from_dir(
                dataset_dir="saved_predictions_view", dataset_type=fo.types.FiftyOneDataset
            ).view()
            
        else:
            # 3. Model Setup
            cfg = YAMLConfig(args.config, resume=args.resume)
            if "HGNetv2" in cfg.yaml_cfg:
                cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
            if args.resume:
                checkpoint = torch.load(args.resume, map_location="cpu")
                if "ema" in checkpoint:
                    state = checkpoint["ema"]["module"]
                else:
                    state = checkpoint["model"]
            else:
                raise AttributeError("Only support resume to load model.state_dict by now.")

            cfg.model.load_state_dict(state)
            
            # Take a subset if desired (remove `.take(100)` to run on the whole dataset)
            predictions_view = dataset.take(100, seed=51)

            model = CustomModel(cfg)
            L = model.model.decoder.decoder.eval_idx
            
            # 4. Apply models and save predictions
            for i in [L]:
                model.model.decoder.decoder.eval_idx = i
                label_field = "predictions{:d}".format(i)
                predictions_view.apply_model(model, label_field=label_field)

            # 5. Evaluate
            for i in [L]:
                label_field = "predictions{:d}".format(i)
                predictions_view = predictions_view.filter_labels(
                    label_field, F("confidence") > 0.5, only_matches=False
                )
                eval_key = "eval{:d}".format(i)
                
                # Check if ground truth actually exists before evaluating
                if "ground_truth" in dataset.get_field_schema():
                    _ = predictions_view.evaluate_detections(
                        label_field,
                        gt_field="ground_truth",
                        eval_key=eval_key,
                        compute_mAP=True,
                    )
                else:
                    print("Warning: 'ground_truth' field not found. Skipping evaluation.")

            # 6. Export Cache
            predictions_view.export(
                export_dir="saved_predictions_view", dataset_type=fo.types.FiftyOneDataset
            )

        # Display the filtered view
        session.view = predictions_view

        # Keep the session open
        while True:
            time.sleep(1)
            
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        print("Shutting down session")
        if "session" in locals():
            session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to config file")
    parser.add_argument("--resume", "-r", type=str, required=True, help="Path to checkpoint")
    
    # New Arguments for Custom Dataset
    parser.add_argument("--dataset_dir", "-d", type=str, required=True, help="Path to your custom dataset directory")
    parser.add_argument("--dataset_name", "-n", type=str, default="my-custom-dataset", help="Name of the dataset in FiftyOne")
    
    args = parser.parse_args()

    main(args)