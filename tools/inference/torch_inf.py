"""
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import os
import sys

import cv2  # Added for video processing
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from src.core import YAMLConfig

# 1. Define your specific class names
INPUT_SIZE=1280
CLASS_NAMES = ['column', 'girder', 'beam']

# 2. Map exact RGB colors to each class ID
CLASS_COLORS = {
    0: (255, 0, 0),    # Red
    1: (0, 255, 0),    # Green
    2: (0, 0, 255)     # Blue
}

# 3. Setup the Font (Increase text size here)
FONT_SIZE = 24
try:
    # Try loading a standard TrueType font. 
    # (Change 'arial.ttf' to a specific file path if needed for your OS)
    my_font = ImageFont.truetype("arial.ttf", FONT_SIZE)
except IOError:
    # Fallback if arial.ttf is not found on your system
    try:
        my_font = ImageFont.load_default(size=FONT_SIZE) # Requires Pillow >= 10.1.0
    except TypeError:
        my_font = ImageFont.load_default() # Older Pillow versions


def draw(images, labels, boxes, scores, output_dir=None, file_names=None, thrh=0.4):
    for i, im_pil in enumerate(images):
        # Convert PIL Image to NumPy array (RGB) for OpenCV processing
        img = np.array(im_pil)

        # Filter boxes and labels by score threshold
        scr = scores[i]
        lab = labels[i][scr > thrh]
        box = boxes[i][scr > thrh]

        # ==========================================
        # VISUALIZATION (Spotlight + Alpha Blending)
        # ==========================================
        
        # --- Step 1: Dim the background (Spotlight effect) ---
        DIM_VALUE = 120 # Adjust this value to make background darker/lighter
        dimmed_img = np.clip(img.astype(np.int16) - DIM_VALUE, 0, 255).astype(np.uint8)
        
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        
        # Draw all valid bounding boxes onto the mask
        for b in box:
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
            
        # Combine the original image (inside boxes) with the dimmed image (outside boxes)
        base_vis = np.where(mask[..., None] == 255, img, dimmed_img)

        # --- Step 2: Fill boxes with alpha=0.6 ---
        overlay = base_vis.copy()
        
        for j, b in enumerate(box):
            x1, y1, x2, y2 = map(int, b)
            class_id = int(lab[j].item())
            
            # Get class color (RGB)
            color = CLASS_COLORS.get(class_id, (128, 128, 128)) 
            
            # Draw solid colored rectangle on the overlay
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            
        alpha = 0.6
        # Blend the solid overlay with the spotlight background
        blended = cv2.addWeighted(overlay, alpha, base_vis, 1 - alpha, 0)

        # Convert back to PIL Image for the saving logic
        final_im = Image.fromarray(blended)

        # ==========================================
        # SAVE LOGIC
        # ==========================================
        # Only save to disk if an output_dir is provided
        if output_dir is not None:
            if file_names is not None and i < len(file_names):
                safe_name = file_names[i]
            else:
                raw_name = getattr(im_pil, "filename", f"output_{i}.jpg")
                safe_name = os.path.basename(raw_name)

            os.makedirs(output_dir, exist_ok=True)
            final_im.save(os.path.join(output_dir, safe_name))


def process_image(model, device, file_path, output_dir):
    orig_file_name = os.path.basename(file_path)
    im_pil = Image.open(file_path).convert("RGB")
    w, h = im_pil.size
    orig_size = torch.tensor([[w, h]]).to(device)

    transforms = T.Compose(
        [
            T.Resize((INPUT_SIZE, INPUT_SIZE)),
            T.ToTensor(),
        ]
    )
    im_data = transforms(im_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(im_data, orig_size)
        labels, boxes, scores = output

    draw([im_pil], labels, boxes, scores, output_dir=output_dir, file_names=[orig_file_name])


def process_folder(model, device, folder_path, output_dir, batch_size=8):
    """Processes images within a directory using batched inference for speed."""
    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")
    os.makedirs(output_dir, exist_ok=True)
    
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_extensions)]
    
    if not image_files:
        print(f"No valid images found in directory: {folder_path}")
        return

    print(f"Found {len(image_files)} images. Starting batched inference (Batch Size: {batch_size})...")
    
    transforms_pipe = T.Compose([
        T.Resize((INPUT_SIZE, INPUT_SIZE)),
        T.ToTensor(),
    ])
    
    for i in range(0, len(image_files), batch_size):
        batch_files = image_files[i : i + batch_size]
        
        batch_images = []
        batch_tensors = []
        batch_orig_sizes = []
        batch_file_names = []

        # 1. Load and prepare the batch
        for file_name in batch_files:
            file_path = os.path.join(folder_path, file_name)
            im_pil = Image.open(file_path).convert("RGB")
            w, h = im_pil.size
            
            batch_images.append(im_pil)
            batch_orig_sizes.append([w, h])
            batch_tensors.append(transforms_pipe(im_pil))
            batch_file_names.append(file_name)

        # 2. Stack into tensors
        im_data = torch.stack(batch_tensors).to(device)
        orig_sizes = torch.tensor(batch_orig_sizes).to(device)

        # 3. Model Inference
        with torch.no_grad():
            output = model(im_data, orig_sizes)
            labels, boxes, scores = output

        # 4. Draw and Save
        draw(batch_images, labels, boxes, scores, output_dir=output_dir, file_names=batch_file_names)
        
        # Print progress
        processed_count = min(i + batch_size, len(image_files))
        print(f"Processed {processed_count}/{len(image_files)} images...")
            
    print(f"Folder processing complete. Results saved to '{output_dir}'.")


def process_video(model, device, file_path):
    cap = cv2.VideoCapture(file_path)

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter("torch_results.mp4", fourcc, fps, (orig_w, orig_h))

    transforms = T.Compose(
        [
            T.Resize((INPUT_SIZE, INPUT_SIZE)),
            T.ToTensor(),
        ]
    )

    frame_count = 0
    print("Processing video frames...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convert frame to PIL image
        frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        w, h = frame_pil.size
        orig_size = torch.tensor([[w, h]]).to(device)

        im_data = transforms(frame_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(im_data, orig_size)
            labels, boxes, scores = output

        # Draw detections on the frame
        draw([frame_pil], labels, boxes, scores, output_dir=None)

        # Convert back to OpenCV image
        frame = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)

        # Write the frame
        out.write(frame)
        frame_count += 1

        if frame_count % 10 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    out.release()
    print("Video processing complete. Result saved as 'torch_results.mp4'.")


def main(args):
    """Main function"""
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

    # Load train mode state and convert to deploy mode
    cfg.model.load_state_dict(state)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    device = args.device
    model = Model().to(device)
    model.eval() # Ensure model is in evaluation mode

    # Check if the input file is a directory, image, or video
    file_path = args.input
    if os.path.isdir(file_path):
        # Process as folder of images with batching
        process_folder(model, device, file_path, args.output_dir, batch_size=args.batch_size)
    elif os.path.splitext(file_path)[-1].lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
        # Process as single image
        process_image(model, device, file_path, args.output_dir)
        print("Image processing complete.")
    else:
        # Process as video
        process_video(model, device, file_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, required=True)
    parser.add_argument("-i", "--input", type=str, required=True)
    parser.add_argument("-d", "--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("-b", "--batch_size", type=int, default=8, help="Batch size for folder inference") # New argument

    args = parser.parse_args()
    main(args)