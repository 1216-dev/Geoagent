from __future__ import annotations
import os
import json
import random
import yaml
import glob
try:
    import open3d as o3d
    import numpy as np
except ImportError:
    o3d = None
    np = None

OBJECT_LABELS = [
    "chair", "table", "sofa", "bed", "desk", "shelf",
    "lamp", "tv", "plant", "monitor", "door", "window",
    "cabinet", "chair", "table", "chair"
]

def check_scannet_available(scannet_path: str) -> bool:
    """
    Returns True if scannet_path exists and contains at least one
    valid scene folder with all 4 required files.
    Returns False otherwise.
    """
    if not os.path.exists(scannet_path):
        return False
    for scene_dir in os.listdir(scannet_path):
        full_path = os.path.join(scannet_path, scene_dir)
        if os.path.isdir(full_path) and scene_dir.startswith("scene"):
            f1 = os.path.join(full_path, f"{scene_dir}_vh_clean_2.ply")
            f2 = os.path.join(full_path, f"{scene_dir}.aggregation.json")
            f3 = os.path.join(full_path, f"{scene_dir}_vh_clean.segs.json")
            f4 = os.path.join(full_path, f"{scene_dir}.txt")
            if os.path.exists(f1) and os.path.exists(f2) and os.path.exists(f3) and os.path.exists(f4):
                return True
    return False

def print_scannet_instructions() -> None:
    """Prints clear instructions when ScanNet is not found."""
    print("ScanNet not found.")
    print("To use ScanNet:")
    print("  1. Request access at: http://www.scan-net.org/")
    print("  2. Download scenes using the official ScanNet download script.")
    print("  3. Place scene folders under: data/raw/scannet/")
    print("     Expected structure:")
    print("       data/raw/scannet/")
    print("         scene0000_00/")
    print("           scene0000_00_vh_clean_2.ply")
    print("           scene0000_00.aggregation.json")
    print("           scene0000_00_vh_clean.segs.json")
    print("           scene0000_00.txt")
    print("  4. Set dataset_mode: \"scannet\" in configs/config.yaml")
    print("  Falling back to synthetic scene generation.")

def parse_scannet_scene(scene_dir: str) -> list[dict]:
    scene_id = os.path.basename(scene_dir)
    agg_file = os.path.join(scene_dir, f"{scene_id}.aggregation.json")
    segs_file = os.path.join(scene_dir, f"{scene_id}_vh_clean.segs.json")
    ply_file = os.path.join(scene_dir, f"{scene_id}_vh_clean_2.ply")
    
    with open(agg_file, "r") as f:
        agg_data = json.load(f)
    
    with open(segs_file, "r") as f:
        segs_data = json.load(f)
        
    pcd = o3d.io.read_point_cloud(ply_file)
    points = np.asarray(pcd.points)
    
    seg_indices = segs_data["segIndices"]
    seg_indices = np.array(seg_indices)
    
    objects = []
    
    for seg_group in agg_data.get("segGroups", []):
        obj_id = f"{scene_id}_obj_{seg_group['objectId']}"
        label = seg_group["label"]
        segments = set(seg_group["segments"])
        
        mask = np.isin(seg_indices, list(segments))
        obj_points = points[mask]
        
        point_count = len(obj_points)
        if point_count < 50:
            continue
            
        mean_xyz = np.mean(obj_points, axis=0)
        min_xyz = np.min(obj_points, axis=0)
        max_xyz = np.max(obj_points, axis=0)
        
        pos = (float(mean_xyz[0]), float(mean_xyz[1]), float(mean_xyz[2]))
        dx = float(max_xyz[0] - min_xyz[0])
        dy = float(max_xyz[1] - min_xyz[1])
        dz = float(max_xyz[2] - min_xyz[2])
        
        objects.append({
            "id": obj_id,
            "label": label,
            "position": pos,
            "bbox": (dx, dy, dz),
            "point_count": point_count,
            "uncertainty": 0.0
        })
    return objects

def parse_all_scannet_scenes(scannet_root: str, max_scenes: int = 10) -> list[list[dict]]:
    scenes = []
    count = 0
    for scene_dir in sorted(os.listdir(scannet_root)):
        if count >= max_scenes:
            break
        full_path = os.path.join(scannet_root, scene_dir)
        if os.path.isdir(full_path) and scene_dir.startswith("scene"):
            objs = parse_scannet_scene(full_path)
            scenes.append(objs)
            count += 1
            print(f"Loaded scene {count}/{max_scenes}: {scene_dir} ({len(objs)} objects)")
    return scenes

def generate_synthetic_object(obj_id: str, label: str, config: dict) -> dict:
    x = random.uniform(0.0, 6.0)
    y = random.uniform(0.0, 6.0)
    z = random.uniform(0.0, 0.5)
    
    bbox_table = {
        "chair": (0.5, 0.7, 0.5, 0.7, 0.8, 1.1),
        "table": (1.0, 1.8, 0.6, 1.0, 0.7, 0.9),
        "sofa": (1.8, 2.4, 0.8, 1.0, 0.9, 1.1),
        "bed": (1.4, 1.8, 1.8, 2.2, 0.5, 0.7),
        "desk": (1.0, 1.4, 0.5, 0.7, 0.7, 0.9),
        "shelf": (0.8, 1.2, 0.3, 0.4, 1.6, 2.2),
        "lamp": (0.2, 0.4, 0.2, 0.4, 1.3, 1.8),
        "tv": (1.0, 1.6, 0.1, 0.2, 0.6, 1.0),
        "plant": (0.3, 0.5, 0.3, 0.5, 0.4, 0.8),
        "monitor": (0.4, 0.6, 0.1, 0.2, 0.3, 0.5),
        "door": (0.8, 1.0, 0.1, 0.2, 2.0, 2.2),
        "window": (0.8, 1.4, 0.1, 0.2, 1.0, 1.4),
        "cabinet": (0.8, 1.2, 0.4, 0.6, 1.4, 1.8),
        "default": (0.4, 0.8, 0.4, 0.8, 0.5, 1.0)
    }
    
    ranges = bbox_table.get(label, bbox_table["default"])
    dx = random.uniform(ranges[0], ranges[1])
    dy = random.uniform(ranges[2], ranges[3])
    dz = random.uniform(ranges[4], ranges[5])
    
    return {
        "id": obj_id,
        "label": label,
        "position": (x, y, z),
        "bbox": (dx, dy, dz),
        "uncertainty": 0.0
    }

def check_overlap(obj1: dict, obj2: dict) -> bool:
    x1, y1, z1 = obj1["position"]
    dx1, dy1, dz1 = obj1["bbox"]
    x2, y2, z2 = obj2["position"]
    dx2, dy2, dz2 = obj2["bbox"]
    
    minx1, maxx1 = x1 - dx1/2, x1 + dx1/2
    miny1, maxy1 = y1 - dy1/2, y1 + dy1/2
    minz1, maxz1 = z1 - dz1/2, z1 + dz1/2
    
    minx2, maxx2 = x2 - dx2/2, x2 + dx2/2
    miny2, maxy2 = y2 - dy2/2, y2 + dy2/2
    minz2, maxz2 = z2 - dz2/2, z2 + dz2/2
    
    overlap_x = max(0.0, min(maxx1, maxx2) - max(minx1, minx2))
    overlap_y = max(0.0, min(maxy1, maxy2) - max(miny1, miny2))
    overlap_z = max(0.0, min(maxz1, maxz2) - max(minz1, minz2))
    
    return (overlap_x * overlap_y * overlap_z) > 0

def generate_synthetic_scene(scene_id: str, n_objects: int, config: dict) -> list[dict]:
    objects = []
    labels = ["chair", "chair", "table"]
    while len(labels) < n_objects:
        labels.append(random.choice(OBJECT_LABELS))
        
    for i, label in enumerate(labels):
        obj_id = f"{scene_id}_obj_{i}"
        
        for _ in range(10):
            obj = generate_synthetic_object(obj_id, label, config)
            overlap = any(check_overlap(obj, existing) for existing in objects)
            if not overlap:
                objects.append(obj)
                break
        else:
            objects.append(obj)
            
    return objects

def generate_all_synthetic_scenes(config: dict) -> list[list[dict]]:
    scenes = []
    sc_count = config.get("synthetic_scene_count", 5)
    obj_count = config.get("synthetic_objects_per_scene", 8)
    for i in range(sc_count):
        scene_id = f"scene_{i:04d}"
        objs = generate_synthetic_scene(scene_id, obj_count, config)
        scenes.append(objs)
        print(f"Generated scene {i+1}/{sc_count}: {len(objs)} objects")
    return scenes

def load_dataset(config: dict) -> list[list[dict]]:
    mode = config.get("perception_mode", config.get("dataset_mode", "synthetic"))
    
    if mode == "image":
        from src.perception.pipeline import process_image_directory
        import glob
        import os
        input_dir = config.get("image_input_dir", "data/raw/images")
        found = False
        if os.path.exists(input_dir):
            for ext in ["*.jpg", "*.jpeg", "*.png"]:
                if glob.glob(os.path.join(input_dir, ext)):
                    found = True
                    break
                    
        if found:
            return process_image_directory(config)
        else:
            print(f"No images found in {input_dir}. Add .jpg or .png files.")
            print("Falling back to synthetic mode.")
            mode = "synthetic"
            
    if mode == "scanrefer":
        from src.data.scanrefer_parser import parse_scanrefer
        return parse_scanrefer(config)

    if mode == "scannet":
        scannet_path = config.get("scannet_path", "data/raw/scannet")
        max_scenes = config.get("scannet_max_scenes", 10)
        if check_scannet_available(scannet_path):
            return parse_all_scannet_scenes(scannet_path, max_scenes)
        else:
            print_scannet_instructions()
            # fallback intentionally
            
    return generate_all_synthetic_scenes(config)

def save_processed_scenes(scenes: list[list[dict]], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    total_objects = 0
    label_dist = {}
    
    for i, sc in enumerate(scenes):
        sc_file = os.path.join(output_dir, f"scene_{i:04d}.json")
        with open(sc_file, "w") as f:
            json.dump(sc, f, indent=2)
        total_objects += len(sc)
        
        for obj in sc:
            label = obj["label"]
            label_dist[label] = label_dist.get(label, 0) + 1
            
    summary = {
        "total_scenes": len(scenes),
        "total_objects": total_objects,
        "label_distribution": label_dist
    }
    summary_file = os.path.join(output_dir, "dataset_summary.json")
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    config_path = "configs/config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    scenes = load_dataset(config)
    save_processed_scenes(scenes, config.get("processed_scenes_dir", "data/processed"))
    
    with open(os.path.join(config.get("processed_scenes_dir", "data/processed"), "dataset_summary.json"), "r") as f:
        summary = json.load(f)
    print("Dataset Summary:")
    print(json.dumps(summary, indent=2))
