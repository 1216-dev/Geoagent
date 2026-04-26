"""
Real image → point cloud → scene graph pipeline.
Uses YOLOv8n for real object detection, OpenCV+numpy for depth/point cloud.
Runs in ~3-5 seconds on CPU.
"""
import cv2
import numpy as np
import json
import os
from PIL import Image


# ── Pseudo-depth estimation ─────────────────────────────────────────────────
def estimate_pseudo_depth(rgb):
    """Return [H,W] depth map in metres (0.5–5.0m)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float)
    L   = lab[:, :, 0] / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(float)
    sat = hsv[:, :, 1] / 255.0
    closeness = 0.6 * L + 0.4 * sat
    depth = 1.0 - closeness
    depth = cv2.GaussianBlur(depth.astype(np.float32), (21, 21), 0)
    depth = 0.5 + (depth - depth.min()) / (depth.max() - depth.min() + 1e-6) * 4.5
    return depth


# ── Real object detection via YOLOv8n ───────────────────────────────────────
def detect_objects_yolo(rgb):
    """Run YOLOv8n on the image; return list of {label, bbox, conf}."""
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")           # downloads once (~6 MB), then cached
    results = model(rgb, verbose=False)
    objects = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf  = float(box.conf[0])
        cls   = int(box.cls[0])
        label = model.names[cls]
        if conf < 0.08:                  # ultra-sensitive, let LLM Agent filter it later
            continue
        objects.append({
            "label": label,
            "bbox":  [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
            "conf":  round(conf, 3),
        })
    return objects

# ── LLM Vision Agent (Semantic Filter) ──────────────────────────────────────
def llm_vision_agent(raw_objects):
    """
    Acts as an advanced LLM Vision Agent.
    Takes noisy, ultra-sensitive YOLO detections (big & small) and uses GPT to 
    semantically merge, filter, and reason about the scene objects.
    """
    import os, json
    
    # If no API key or no objects, bypass LLM and just return highest conf deduplicated
    if not os.environ.get("OPENAI_API_KEY") or not raw_objects:
        seen = {}
        for obj in sorted(raw_objects, key=lambda o: -o["conf"]):
            if obj["label"] not in seen:
                seen[obj["label"]] = obj
        return list(seen.values())

    from openai import OpenAI
    client = OpenAI()
    
    # Create a dense prompt for the agent
    prompt = f"""You are the 'VisionAgent' for a 3D perception pipeline.
You have been given a raw, highly sensitive list of bounding box detections from YOLO.
There may be duplicates, false positives, or fragmented parts.
RAW DETECTIONS: {json.dumps(raw_objects)}

TASK:
1. Merge overlapping or duplicate labels.
2. Keep tiny/small objects if they make contextual sense together.
3. Return a clean JSON array of the valid objects, keeping their exact ORIGINAL 'bbox' and 'conf' fields.
Output ONLY valid JSON like:
[
  {{"label": "chair", "bbox": [10, 20, 50, 50], "conf": 0.85}},
  ...
]
Do not use markdown blocks."""

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.1,
            messages=[{"role": "system", "content": prompt}]
        )
        clean_text = resp.choices[0].message.content.strip().replace("```json", "").replace("```", "")
        cleaned_objects = json.loads(clean_text)
        return cleaned_objects
    except BaseException as e:
        print("VisionAgent LLM failed, falling back to heuristic deduplication:", e)
        seen = {}
        for obj in sorted(raw_objects, key=lambda o: -o["conf"]):
            if obj["label"] not in seen:
                seen[obj["label"]] = obj
        return list(seen.values())


# ── Point cloud from depth ──────────────────────────────────────────────────
def build_point_cloud(rgb, depth, max_pts=5000):
    H, W = rgb.shape[:2]
    fx = fy = max(W, H) * 0.8
    cx, cy = W / 2, H / 2
    ys, xs = np.mgrid[0:H, 0:W]
    xs_flat = xs.reshape(-1).astype(float)
    ys_flat = ys.reshape(-1).astype(float)
    d_flat  = depth.reshape(-1)
    r_flat  = rgb[:, :, 0].reshape(-1)
    g_flat  = rgb[:, :, 1].reshape(-1)
    b_flat  = rgb[:, :, 2].reshape(-1)
    # Random subsample
    n = len(xs_flat)
    idx = np.random.choice(n, min(max_pts, n), replace=False)
    Xw = (xs_flat[idx] - cx) / fx * d_flat[idx]
    Yw = (ys_flat[idx] - cy) / fy * d_flat[idx]
    Zw = d_flat[idx]
    pts = [{"x": round(float(Xw[i]), 4), "y": round(float(-Yw[i]), 4),
             "z": round(float(Zw[i]), 4),
             "r": int(r_flat[idx[i]]), "g": int(g_flat[idx[i]]), "b": int(b_flat[idx[i]])}
           for i in range(len(idx))]
    return pts



# ── Map YOLO detections → 3-D scene nodes ───────────────────────────────────
def objects_to_scene_nodes(objects, depth, img_size):
    W, H = img_size
    nodes = []
    for i, obj in enumerate(objects):
        x, y, w, h = obj["bbox"]
        cx_px = x + w / 2
        cy_px = y + h / 2
        # Sample depth at bbox center (clipped to image)
        dx = int(np.clip(cy_px, 0, depth.shape[0] - 1))
        dy = int(np.clip(cx_px, 0, depth.shape[1] - 1))
        z = float(depth[dx, dy])
        fx = fy = max(W, H) * 0.8
        Xw = (cx_px - W / 2) / fx * z
        Yw = -(cy_px - H / 2) / fy * z
        nodes.append({
            "id":         f"obj_{i:02d}",
            "label":      obj["label"],
            "position":   [round(Xw, 3), round(Yw, 3), round(z, 3)],
            "confidence": obj["conf"],
            "bbox_px":    obj["bbox"],  # explicitly pass for frontend volume sizing
        })
    return nodes


# ── Compute spatial edges ────────────────────────────────────────────────────
def compute_edges(nodes):
    edges = []
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if i >= j:
                continue
            ax, ay, az = a["position"]
            bx, by, bz = b["position"]
            dx, dy, dz = bx - ax, by - ay, bz - az
            dist = (dx**2 + dy**2 + dz**2) ** 0.5
            if dist > 8.0:           # skip very distant pairs
                continue
            if dist < 0.5:           # only "near" if extremely close
                edges.append({"source": a["label"], "target": b["label"],
                               "relation": "near", "type": "near"})
                continue
            # Dominant axis → relation
            adx, ady, adz = abs(dx), abs(dy), abs(dz)
            if adx >= ady and adx >= adz:
                rel   = "right_of" if dx > 0 else "left_of"
                etype = "lr"
            elif ady >= adx and ady >= adz:
                rel   = "above" if dy > 0 else "below"
                etype = "ab"
            else:
                rel   = "in_front_of" if dz < 0 else "behind"
                etype = "depth"
            edges.append({
                "source": a["label"], "target": b["label"],
                "relation": rel, "type": etype,
            })
    return edges



# ── Main entry point ─────────────────────────────────────────────────────────
def process_image(image_path, output_dir="data/processed/perception", scene_id=None):
    os.makedirs(output_dir, exist_ok=True)
    print(f"Processing: {image_path}")

    pil = Image.open(image_path).convert("RGB")
    pil.thumbnail((640, 480))
    rgb = np.array(pil)
    H, W = rgb.shape[:2]
    print(f"  Image size: {W}x{H}")

    depth = estimate_pseudo_depth(rgb)
    print(f"  Depth range: {depth.min():.2f}m – {depth.max():.2f}m")

    print("  Running YOLOv8n object detection (ultra-sensitive)…")
    raw_objects = detect_objects_yolo(rgb)
    print(f"  Raw objects found: {len(raw_objects)}")

    print("  Triggering LLM Vision Agent for semantic filtering…")
    objects = llm_vision_agent(raw_objects)
    print(f"  VisionAgent output: {[o['label'] for o in objects]}")

    points = build_point_cloud(rgb, depth, max_pts=5000)
    print(f"  Point cloud: {len(points)} pts")

    nodes = objects_to_scene_nodes(objects, depth, (W, H))
    edges = compute_edges(nodes)

    stem = scene_id or os.path.splitext(os.path.basename(image_path))[0]

    # Full point cloud JSON
    pc_result = {
        "source_image": image_path,
        "scene_id":     stem,
        "image_size":   [W, H],
        "depth_range":  [round(float(depth.min()), 2), round(float(depth.max()), 2)],
        "point_cloud":  points,
        "nodes":        nodes,
        "edges":        edges,
    }
    out_path = os.path.join(output_dir, f"{stem}_pointcloud.json")
    with open(out_path, "w") as f:
        json.dump(pc_result, f)
    print(f"  Saved → {out_path}")

    # Slim scene JSON (no raw points)
    scene_result = {
        "source_image": image_path,
        "scene_id":     stem,
        "image_size":   [W, H],
        "depth_range":  [round(float(depth.min()), 2), round(float(depth.max()), 2)],
        "nodes":        nodes,
        "edges":        edges,
    }
    scene_path = os.path.join(output_dir, f"{stem}_scene.json")
    with open(scene_path, "w") as f:
        json.dump(scene_result, f)
    print(f"  Saved → {scene_path}")

    return {**pc_result, "num_points": len(points)}


if __name__ == "__main__":
    for img in ["data/raw/images/room1.jpg", "data/raw/images/room2.jpg"]:
        if os.path.exists(img):
            r = process_image(img)
            print(f"  Nodes: {[n['label'] for n in r['nodes']]}")
            print(f"  Edges: {len(r['edges'])}\n")
        else:
            print(f"Not found: {img}")
