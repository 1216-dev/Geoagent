from __future__ import annotations
import torch
import numpy as np
from PIL import Image

def load_depth_model(config: dict):
    model_name = config.get("depth_model", "zoedepth")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading depth model {model_name} on device: {device}")
    
    if model_name == "zoedepth":
        model = torch.hub.load("isl-org/ZoeDepth", "ZoeD_NK", pretrained=True)
        model.eval()
        model.to(device)
        return {"type": "zoedepth", "model": model, "device": device}
    elif model_name == "depth_anything_v2":
        from transformers import pipeline
        print("WARNING: Depth-Anything outputs relative depth.")
        print("Set manual_scale_factor in config to convert to metric. Recommended: use ZoeDepth for metric accuracy.")
        pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=device)
        return {"type": "depth_anything_v2", "model": pipe, "device": device}
    else:
        raise ValueError(f"Unknown depth model: {model_name}")

def estimate_depth(image: np.ndarray, model_dict, config: dict) -> np.ndarray:
    model_type = model_dict["type"]
    model = model_dict["model"]
    
    h, w, _ = image.shape
    pil_image = Image.fromarray(image)
    scale_factor = config.get("manual_scale_factor", 1.0)
    
    if model_type == "zoedepth":
        depth_map = model.infer_pil(pil_image)
        if depth_map.shape != (h, w):
            depth_img = Image.fromarray(depth_map).resize((w, h), Image.BILINEAR)
            depth_map = np.array(depth_img)
        return depth_map * scale_factor
    elif model_type == "depth_anything_v2":
        result = model(pil_image)
        depth_pil = result["depth"]
        if depth_pil.size != (w, h):
            depth_pil = depth_pil.resize((w, h), Image.BILINEAR)
        depth_map = np.array(depth_pil).astype(np.float32)
        print("Depth-Anything relative scale being applied.")
        return depth_map * scale_factor
    return np.zeros((h, w), dtype=np.float32)
