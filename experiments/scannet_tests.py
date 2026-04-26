from __future__ import annotations
import os
import json
import numpy as np

def generate_mock_scannet_scene(scene_dir: str, object_schemas: list[dict]):
    os.makedirs(scene_dir, exist_ok=True)
    scene_id = os.path.basename(scene_dir)
    
    import open3d as o3d
    
    # 1. Gen aggregation JSON
    agg_file = os.path.join(scene_dir, f"{scene_id}.aggregation.json")
    agg_data = {"segGroups": []}
    
    all_points = []
    seg_indices = []
    current_point_idx = 0
    
    for i, schema in enumerate(object_schemas):
        label = schema["label"]
        p_count = schema["point_count"]
        # build random points
        obj_pts = np.random.rand(p_count, 3)
        all_points.append(obj_pts)
        
        sg_id = i + 1
        # segments list
        agg_data["segGroups"].append({
            "objectId": i,
            "id": sg_id,
            "label": label,
            "segments": [sg_id]
        })
        
        # map to points
        seg_indices.extend([sg_id] * p_count)
        
    with open(agg_file, "w") as f:
        json.dump(agg_data, f)
        
    # 2. Gen Seg indices
    segs_file = os.path.join(scene_dir, f"{scene_id}_vh_clean.segs.json")
    with open(segs_file, "w") as f:
        json.dump({"segIndices": seg_indices}, f)
        
    # 3. Write PLY
    ply_file = os.path.join(scene_dir, f"{scene_id}_vh_clean_2.ply")
    pcd = o3d.geometry.PointCloud()
    if all_points:
        pcd.points = o3d.utility.Vector3dVector(np.vstack(all_points))
    o3d.io.write_point_cloud(ply_file, pcd)
    
    # 4. text metadata
    txt_file = os.path.join(scene_dir, f"{scene_id}.txt")
    with open(txt_file, "w") as f:
        f.write("mock")

if __name__ == "__main__":
    from src.data.dataset_loader import parse_scannet_scene
    
    test_dir = "data/raw/scannet_mock"
    os.makedirs(test_dir, exist_ok=True)
    
    # Scene 1: Normal standard scene
    s1 = os.path.join(test_dir, "scene0001_00")
    generate_mock_scannet_scene(s1, [
        {"label": "table", "point_count": 500},
        {"label": "chair", "point_count": 300},
    ])
    
    # Scene 2: Dropout points < 50
    s2 = os.path.join(test_dir, "scene0002_00")
    generate_mock_scannet_scene(s2, [
        {"label": "sofa", "point_count": 800},
        {"label": "speck_dust", "point_count": 25}, # should drop
        {"label": "tv", "point_count": 100},
    ])
    
    # Scene 3: Ambiguous labels
    s3 = os.path.join(test_dir, "scene0003_00")
    generate_mock_scannet_scene(s3, [
        {"label": "object", "point_count": 1000},
        {"label": "otherfurniture", "point_count": 400},
        {"label": "unknown", "point_count": 150},
    ])
    
    print("Running ScanNet parser tests against edge cases:")
    for directory in [s1, s2, s3]:
        objs = parse_scannet_scene(directory)
        scene_id = os.path.basename(directory)
        print(f"{scene_id} -> Output {len(objs)} objects.")
        for o in objs:
            print(f"   [{o['id']}] lbl: {o['label']}, pts: {o['point_count']}")
