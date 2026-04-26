from __future__ import annotations
import numpy as np

def extract_3d_bbox(
    depth_map: np.ndarray,
    mask: np.ndarray | None,
    fx: float, fy: float, cx: float, cy: float,
    bbox_2d: list[int],
    min_points: int = 50
) -> tuple[tuple, tuple] | None:
    
    x1, y1, x2, y2 = bbox_2d
    
    if mask is not None:
        valid_pixels = mask & (depth_map > 0)
    else:
        valid_pixels = np.zeros_like(depth_map, dtype=bool)
        valid_pixels[y1:y2, x1:x2] = True
        valid_pixels &= (depth_map > 0)
        
    ys, xs = np.where(valid_pixels)
    z_vals = depth_map[ys, xs]
    
    if len(z_vals) < min_points:
        return None
        
    X = (xs - cx) * z_vals / fx
    Y = (ys - cy) * z_vals / fy
    Z = z_vals
    
    pts = np.stack([X, Y, Z], axis=-1)
    
    centroid = np.mean(pts, axis=0)
    
    min_xyz = np.min(pts, axis=0)
    max_xyz = np.max(pts, axis=0)
    
    dims = max_xyz - min_xyz
    dx = max(float(dims[0]), 0.1)
    dy = max(float(dims[1]), 0.1)
    dz = max(float(dims[2]), 0.1)
    
    pos = (float(centroid[0]), float(centroid[1]), float(centroid[2]))
    bbox = (dx, dy, dz)
    return pos, bbox

def detection_to_object_dict(
    detection: dict,
    depth_map: np.ndarray,
    mask: np.ndarray | None,
    fx: float, fy: float, cx: float, cy: float,
    scene_id: str,
    object_index: int,
    config: dict
) -> dict | None:
    
    min_pts = config.get("min_object_points", 50)
    res = extract_3d_bbox(depth_map, mask, fx, fy, cx, cy, detection["bbox_2d"], min_pts)
    if res is None:
        return None
        
    pos, bbox = res
    
    return {
        "id": f"{scene_id}_obj_{object_index:03d}",
        "label": detection["label"],
        "position": pos,
        "bbox": bbox,
        "uncertainty": 1.0 - float(detection["confidence"]),
        "detection_confidence": float(detection["confidence"]),
        "source": "perception"
    }
