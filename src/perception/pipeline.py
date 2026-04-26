from __future__ import annotations
import open3d as o3d
import os
import json
import glob
import numpy as np
from PIL import Image
import yaml
from collections import Counter
import torch

from src.perception.camera_utils import get_intrinsics
from src.perception.depth_estimator import load_depth_model, estimate_depth
from src.perception.object_detector import load_detector, detect_objects, load_sam, get_object_masks
from src.perception.bbox_extractor import detection_to_object_dict

def process_single_image(
    image_path: str,
    scene_id: str,
    depth_dict,
    detector_processor,
    detector_model,
    sam_predictor,
    config: dict
) -> list[dict]:
    
    pil_image = Image.open(image_path).convert("RGB")
    image = np.array(pil_image)
    
    fx, fy, cx, cy = get_intrinsics(image_path, config)
    
    depth_map = estimate_depth(image, depth_dict, config)
    
    detections = detect_objects(image, detector_processor, detector_model, config)
    
    masks = get_object_masks(image, detections, sam_predictor)
    
    valid_objects = []
    for i, (det, mask) in enumerate(zip(detections, masks)):
        obj = detection_to_object_dict(det, depth_map, mask, fx, fy, cx, cy, scene_id, i, config)
        if obj is not None:
            valid_objects.append(obj)
            
    print(f"Scene {scene_id}: {len(valid_objects)} objects detected from {len(detections)} candidates")
    return valid_objects

def process_image_directory(config: dict) -> list[list[dict]]:
    input_dir = config.get("image_input_dir", "data/raw/images")
    output_dir = config.get("image_output_dir", "data/processed/perception")
    os.makedirs(output_dir, exist_ok=True)
    
    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
    image_paths.sort()
    
    if not image_paths:
        return []
        
    depth_dict = load_depth_model(config)
    d_proc, d_model = load_detector(config)
    sam_predictor = load_sam(config)
    
    all_scenes = []
    for path in image_paths:
        scene_id = os.path.splitext(os.path.basename(path))[0]
        objs = process_single_image(path, scene_id, depth_dict, d_proc, d_model, sam_predictor, config)
        
        out_path = os.path.join(output_dir, f"{scene_id}.json")
        with open(out_path, "w") as f:
            json.dump(objs, f, indent=2)
            
        if objs:
            all_scenes.append(objs)
            
    return all_scenes

def save_perception_results(scenes: list[list[dict]], config: dict) -> None:
    output_dir = config.get("image_output_dir", "data/processed/perception")
    os.makedirs(output_dir, exist_ok=True)
    
    total_imgs = len(scenes)
    total_objs = sum(len(s) for s in scenes)
    objs_per_img = [len(s) for s in scenes]
    
    all_labels = []
    for s in scenes:
        all_labels.extend([obj["label"] for obj in s])
    dist = dict(Counter(all_labels))
    
    summary = {
        "total_images": total_imgs,
        "total_objects": total_objs,
        "objects_per_image": objs_per_img,
        "label_distribution": dist,
        "depth_model": config.get("depth_model", "zoedepth"),
        "scale_mode": config.get("depth_scale_mode", "zoedepth_metric")
    }
    
    out_path = os.path.join(output_dir, "perception_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
        
    print("\n" + "="*50)
    print("PERCEPTION PIPELINE SUMMARY")
    print("="*50)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    import yaml
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    print("Starting perception pipeline...")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev}")
    
    print("\nPERCEPTION PIPELINE ACTIVE")
    print("─────────────────────────────────────────────────")
    print(f"Depth model  : {config.get('depth_model')}")
    print(f"Scale mode   : {config.get('depth_scale_mode')}")
    print(f"SAM masking  : {config.get('sam_enabled')}")
    print("\nKnown limitations:")
    print("- Monocular depth has no absolute scale without ZoeDepth metric mode.")
    print("- Camera intrinsics estimated from EXIF if not provided in config.")
    print("- Objects closer than 0.3m or farther than 10m may have poor depth.")
    print("- Overlapping objects may share points if SAM is disabled.")
    print("- near_threshold in config must be tuned to match your scene scale.")
    print("  Recommended starting value for a typical room: 1.5 meters.")
    print("─────────────────────────────────────────────────\n")
    
    scenes = process_image_directory(config)
    if scenes:
        save_perception_results(scenes, config)
    else:
        print("No images found in data/raw/images")
