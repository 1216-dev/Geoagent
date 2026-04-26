from __future__ import annotations
import numpy as np
import torch
import os

def load_detector(config: dict):
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    print("Loading GroundingDINO detector...")
    processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
    model = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return processor, model

def detect_objects(image: np.ndarray, processor, model, config: dict) -> list[dict]:
    labels_str = config.get("detection_labels", "chair . table . sofa . lamp")
    conf_thresh = config.get("detection_confidence", 0.35)
    
    from PIL import Image
    pil_image = Image.fromarray(image)
    
    device = model.device
    inputs = processor(images=pil_image, text=labels_str, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    w, h = pil_image.size
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        box_threshold=conf_thresh,
        text_threshold=conf_thresh,
        target_sizes=[(h, w)]
    )[0]
    
    scores = results["scores"].cpu().tolist()
    labels = results["labels"]
    boxes = results["boxes"].cpu().tolist()
    
    raw_dets = []
    for score, label_opt, box in zip(scores, labels, boxes):
        if score >= conf_thresh:
            label = label_opt if isinstance(label_opt, str) else str(label_opt)
            raw_dets.append({
                "label": label,
                "confidence": score,
                "bbox_2d": [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
            })
            
    # Simple NMS (IoU > 0.5)
    def compute_iou(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = area1 + area2 - inter_area
        return inter_area / union_area if union_area > 0 else 0

    raw_dets.sort(key=lambda x: x["confidence"], reverse=True)
    kept_dets = []
    for d in raw_dets:
        keep = True
        for kd in kept_dets:
            if d["label"] == kd["label"]:
                iou = compute_iou(d["bbox_2d"], kd["bbox_2d"])
                if iou > 0.5:
                    keep = False
                    break
        if keep:
            kept_dets.append(d)
            
    print(f"Found {len(kept_dets)} detections after NMS.")
    return kept_dets

def load_sam(config: dict):
    if not config.get("sam_enabled", True):
        return None
        
    try:
        from segment_anything import sam_model_registry, SamPredictor
        sam_checkpoint = "data/raw/sam_vit_b_01ec64.pth"
        os.makedirs("data/raw", exist_ok=True)
        if not os.path.exists(sam_checkpoint):
            print("Downloading SAM vit_b checkpoint...")
            import urllib.request
            url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
            urllib.request.urlretrieve(url, sam_checkpoint)
            
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry["vit_b"](checkpoint=sam_checkpoint)
        sam.to(device=device)
        return SamPredictor(sam)
    except Exception as e:
        print(f"Failed to load SAM: {e}")
        return None

def get_object_masks(image: np.ndarray, detections: list[dict], sam_predictor) -> list[np.ndarray]:
    if sam_predictor is None:
        return [None] * len(detections)
        
    sam_predictor.set_image(image)
    masks = []
    
    for det in detections:
        box = np.array(det["bbox_2d"])
        m, scores, _ = sam_predictor.predict(
            box=box,
            multimask_output=True
        )
        best_idx = np.argmax(scores)
        masks.append(m[best_idx])
        
    return masks
