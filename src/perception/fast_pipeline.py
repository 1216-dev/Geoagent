"""
Real image → point cloud → scene graph pipeline.
Multi-model YOLO ensemble (n + m + x) with IoU-based NMS deduplication.
Detects all objects — from large furniture to tiny accessories.
"""
import cv2
import numpy as np
import json
import os
import random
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


# ── IoU helper ──────────────────────────────────────────────────────────────
def _iou(boxA, boxB):
    """Compute Intersection-over-Union for two [x,y,w,h] boxes."""
    ax, ay, aw, ah = boxA
    bx, by, bw, bh = boxB
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    unionA = aw * ah + bw * bh - inter
    return inter / (unionA + 1e-9)


def _run_single_model(model_path, rgb, conf_thresh=0.03):
    """Run one YOLO model and return raw detections."""
    from ultralytics import YOLO
    model = YOLO(model_path)
    # Run at multiple input sizes for better small-object coverage
    results = model(rgb, verbose=False, conf=conf_thresh)
    objects = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls  = int(box.cls[0])
        label = model.names[cls]
        w, h = x2 - x1, y2 - y1
        if w < 2 or h < 2:  # skip degenerate boxes
            continue
        objects.append({
            "label": label,
            "bbox":  [int(x1), int(y1), int(w), int(h)],
            "conf":  round(conf, 4),
            "model": os.path.basename(model_path),
        })
    return objects


# ── Multi-model ensemble detection ──────────────────────────────────────────
def detect_objects_ensemble(rgb):
    """
    Run YOLOv8n, YOLOv8m, and YOLOv8x on the image and merge all detections
    using IoU-based NMS deduplication. This catches objects that any single
    model might miss — small, medium, and large.
    """
    # Models to ensemble (will auto-download if not present)
    model_configs = [
        ("yolov8n.pt", 0.03),   # nano: fast, good at small objects
        ("yolov8m.pt", 0.03),   # medium: balanced
        ("yolov8x.pt", 0.03),   # extra-large: best accuracy, catches everything
    ]

    all_detections = []
    for model_path, conf_thresh in model_configs:
        try:
            dets = _run_single_model(model_path, rgb, conf_thresh)
            print(f"    [{model_path}] detected {len(dets)} objects (conf>{conf_thresh})")
            all_detections.extend(dets)
        except Exception as e:
            print(f"    [{model_path}] FAILED: {e} — skipping this model")

    if not all_detections:
        return []

    # ── IoU-based NMS deduplication across models ──
    # Sort by confidence (highest first), then greedily suppress duplicates
    all_detections.sort(key=lambda o: -o["conf"])
    kept = []
    for det in all_detections:
        is_dup = False
        for existing in kept:
            # Same class + high IoU → duplicate
            if det["label"] == existing["label"] and _iou(det["bbox"], existing["bbox"]) > 0.45:
                is_dup = True
                # Keep the higher-confidence one (already sorted, so existing wins)
                break
        if not is_dup:
            kept.append(det)

    print(f"    Ensemble total: {len(all_detections)} raw → {len(kept)} after NMS dedup")
    return kept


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
            "bbox_px":    obj["bbox"],
        })
    return nodes


# ── AABB overlap check (pixel space) ─────────────────────────────────────────
def _overlapping_px(bboxA, bboxB):
    """Return True if two [x,y,w,h] pixel bboxes overlap."""
    ax, ay, aw, ah = bboxA
    bx, by, bw, bh = bboxB
    return (ax < bx + bw and ax + aw > bx and
            ay < by + bh and ay + ah > by)


# ── Compute spatial edges ─────────────────────────────────────────────────────
def compute_edges(nodes):
    """
    Build a rich spatial edge list using 3D geometry:
    - overlapping  : bounding boxes overlap in pixel space
    - near         : 3D distance < 0.8m
    - left_of / right_of : dominant X-axis displacement
    - above / below      : dominant Y-axis displacement
    - in_front_of / behind : dominant Z-axis (depth) displacement
    Each edge carries relation, type, and distance for Graph-RAG scoring.
    """
    edges = []
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if i >= j:
                continue
            ax, ay, az = a["position"]
            bx, by, bz = b["position"]
            dx, dy, dz = bx - ax, by - ay, bz - az
            dist = round((dx**2 + dy**2 + dz**2) ** 0.5, 3)

            if dist > 10.0:          # skip very distant pairs
                continue

            # ── Check for pixel-level overlap first ──
            if (a.get("bbox_px") and b.get("bbox_px") and
                    _overlapping_px(a["bbox_px"], b["bbox_px"])):
                edges.append({
                    "source": a["label"], "target": b["label"],
                    "relation": "overlapping", "type": "overlap",
                    "distance": dist,
                })
                continue

            if dist < 0.8:
                edges.append({
                    "source": a["label"], "target": b["label"],
                    "relation": "near", "type": "near",
                    "distance": dist,
                })
                continue

            # Dominant axis → directional relation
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
                "distance": dist,
            })
    return edges



# ── Main entry point ─────────────────────────────────────────────────────────
def process_image(image_path, output_dir="data/processed/perception", scene_id=None):
    os.makedirs(output_dir, exist_ok=True)
    print(f"Processing: {image_path}")

    pil = Image.open(image_path).convert("RGB")
    pil.thumbnail((1024, 768))  # higher resolution for small object detection
    rgb = np.array(pil)
    H, W = rgb.shape[:2]
    print(f"  Image size: {W}x{H}")

    depth = estimate_pseudo_depth(rgb)
    print(f"  Depth range: {depth.min():.2f}m – {depth.max():.2f}m")

    print("  Running multi-model YOLO ensemble (n + m + x)…")
    objects = detect_objects_ensemble(rgb)
    print(f"  Ensemble output: {len(objects)} unique objects → {[o['label'] for o in objects]}")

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
