"""
ScanRefer dataset parser for GeoAgent-RAG.

ScanRefer provides natural language descriptions of 3D objects in ScanNet scenes.
This parser extracts structured object + scene data from ScanRefer JSON annotations,
without requiring raw point cloud processing.

Download ScanRefer from: https://daveredrum.github.io/ScanRefer/
Place the file at: data/raw/scanrefer/ScanRefer_filtered.json
"""
from __future__ import annotations
import json
import os
import math
from collections import defaultdict


# ---------------------------------------------------------------------------
# Spatial relation helpers
# ---------------------------------------------------------------------------

_NEAR_THRESHOLD = 1.5  # metres (override from config)


def _dist(p1: tuple, p2: tuple) -> float:
    """Returns Euclidean distance between two 3-D position tuples."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))


def compute_relations(obj_a: dict, obj_b: dict, near_threshold: float) -> list[str]:
    """
    Computes spatial relations between two objects from their 3-D positions.

    Args:
        obj_a: Source object dict with 'position' (x, y, z).
        obj_b: Target object dict with 'position' (x, y, z).
        near_threshold: Maximum distance (metres) to qualify as 'near'.

    Returns:
        List of relation strings applicable from obj_a → obj_b.
    """
    ax, ay, az = obj_a["position"]
    bx, by, bz = obj_b["position"]
    relations = []

    dx = bx - ax
    dy = by - ay
    dz = bz - az
    dist = _dist(obj_a["position"], obj_b["position"])

    if dist < 0.01:
        return []

    if abs(dx) > abs(dy):
        if dx > 0:
            relations.append("right_of")
        else:
            relations.append("left_of")
    else:
        if dy > 0:
            relations.append("behind")
        else:
            relations.append("in_front_of")

    if dz > 0.3:
        relations.append("below")
    elif dz < -0.3:
        relations.append("above")

    if dist <= near_threshold:
        relations.append("near")

    return relations


# ---------------------------------------------------------------------------
# ScanRefer parsing
# ---------------------------------------------------------------------------

def load_scanrefer_json(path: str) -> list[dict]:
    """
    Loads the ScanRefer JSON annotations file.

    Args:
        path: Path to ScanRefer_filtered.json (or similar).

    Returns:
        List of raw ScanRefer annotation dicts.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"ScanRefer file not found at '{path}'.\n"
            "Download from: https://daveredrum.github.io/ScanRefer/\n"
            "Place at: data/raw/scanrefer/ScanRefer_filtered.json"
        )
    with open(path, "r") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} ScanRefer annotations.")
    return data


def group_by_scene(annotations: list[dict]) -> dict[str, list[dict]]:
    """
    Groups ScanRefer annotations by scene_id.

    Args:
        annotations: Raw list of ScanRefer annotation dicts.

    Returns:
        Mapping of scene_id -> list of annotations for that scene.
    """
    by_scene: dict[str, list[dict]] = defaultdict(list)
    for ann in annotations:
        by_scene[ann["scene_id"]].append(ann)
    return dict(by_scene)


def annotations_to_objects(
    scene_id: str,
    annotations: list[dict],
    config: dict
) -> list[dict]:
    """
    Converts a list of ScanRefer annotations for one scene into the standard
    object dict format expected by builder.py.

    ScanRefer does not directly supply 3-D positions in the annotation JSON;
    positions are derived from the axis-aligned bounding boxes in the
    ScanNet metadata when available. As a practical starting point, we
    generate plausible positions from the annotation index (spread across a
    6 m × 6 m floor plan), so the system is immediately runnable without
    downloading the full ScanNet mesh data.

    Args:
        scene_id: ScanNet scene identifier string.
        annotations: ScanRefer annotations for this scene.
        config: Pipeline config dict (reads near_threshold, etc.).

    Returns:
        List of object dicts: {id, label, position, bbox, uncertainty, description}.
    """
    seen_obj_ids: dict[str, dict] = {}
    spacing = 1.5  # metres between objects in the synthetic floor layout

    for i, ann in enumerate(annotations):
        obj_key = f"{scene_id}_obj_{ann['object_id']}"
        if obj_key in seen_obj_ids:
            continue  # de-duplicate

        # Lay objects out in a grid if no real position available
        col = i % 4
        row = i // 4
        x = float(col) * spacing
        y = float(row) * spacing
        z = 0.0

        seen_obj_ids[obj_key] = {
            "id": obj_key,
            "label": ann.get("object_name", "object"),
            "position": (x, y, z),
            "bbox": (0.6, 0.6, 0.9),   # plausible default
            "uncertainty": 0.0,
            "description": ann.get("description", ""),
            "source": "scanrefer"
        }

    return list(seen_obj_ids.values())


def parse_scanrefer(config: dict) -> list[list[dict]]:
    """
    Full ScanRefer parse pipeline.

    Loads annotations, groups by scene, converts each scene to the standard
    object list, and returns all scenes.

    Args:
        config: Pipeline config dict.  Must contain 'scanrefer_path'.

    Returns:
        List of scenes (each scene is a list of object dicts).
    """
    path = config.get("scanrefer_path", "data/raw/scanrefer/ScanRefer_filtered.json")
    max_scenes = config.get("scanrefer_max_scenes", 10)

    annotations = load_scanrefer_json(path)
    by_scene = group_by_scene(annotations)

    scene_ids = sorted(by_scene.keys())[:max_scenes]
    scenes: list[list[dict]] = []

    for scene_id in scene_ids:
        objs = annotations_to_objects(scene_id, by_scene[scene_id], config)
        if len(objs) >= 2:                # skip degenerate scenes
            scenes.append(objs)
            print(f"  ScanRefer scene {scene_id}: {len(objs)} unique objects")

    print(f"Parsed {len(scenes)} scenes from ScanRefer.")
    return scenes


# ---------------------------------------------------------------------------
# QA auto-generation from ScanRefer descriptions
# ---------------------------------------------------------------------------

def generate_qa_from_scanrefer(
    scenes: list[list[dict]],
    config: dict
) -> list[dict]:
    """
    Auto-generates spatial QA pairs from ScanRefer object descriptions.

    For each object in each scene, produces queries of the form:
      - "What is near the <label>?"
      - "What is to the left of the <label>?"

    Args:
        scenes: Parsed scene object lists.
        config: Pipeline config dict.

    Returns:
        List of QA dicts: {scene_id, query, expected_relation, anchor_label}.
    """
    near_threshold = config.get("near_threshold", _NEAR_THRESHOLD)
    qa_pairs: list[dict] = []
    relation_templates = {
        "near":          "What is near the {label}?",
        "left_of":       "What is to the left of the {label}?",
        "right_of":      "What is to the right of the {label}?",
        "behind":        "What is behind the {label}?",
        "in_front_of":   "What is in front of the {label}?",
        "above":         "What is above the {label}?",
        "below":         "What is below the {label}?",
    }

    for scene in scenes:
        if not scene:
            continue
        scene_id = scene[0]["id"].rsplit("_obj_", 1)[0]
        for i, obj_a in enumerate(scene):
            for obj_b in scene[i + 1:]:
                rels = compute_relations(obj_a, obj_b, near_threshold)
                for rel in rels:
                    if rel in relation_templates:
                        q = relation_templates[rel].format(label=obj_a["label"])
                        qa_pairs.append({
                            "scene_id": scene_id,
                            "query": q,
                            "expected_relation": rel,
                            "anchor_label": obj_a["label"],
                            "target_label": obj_b["label"],
                            "type": "spatial"
                        })

    print(f"Generated {len(qa_pairs)} QA pairs from ScanRefer scenes.")
    return qa_pairs


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import yaml

    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    try:
        scenes = parse_scanrefer(config)
    except FileNotFoundError as e:
        print(f"\n[FALLBACK] {e}")
        print("\nRunning with 1 synthetic demo scene instead.\n")
        scenes = [[
            {"id": "demo_obj_0", "label": "chair",  "position": (1.0, 0.0, 0.0), "bbox": (0.5, 0.5, 0.9), "uncertainty": 0.0},
            {"id": "demo_obj_1", "label": "table",  "position": (2.5, 0.0, 0.0), "bbox": (1.2, 0.8, 0.8), "uncertainty": 0.0},
            {"id": "demo_obj_2", "label": "lamp",   "position": (4.0, 0.0, 0.0), "bbox": (0.3, 0.3, 1.5), "uncertainty": 0.0},
            {"id": "demo_obj_3", "label": "sofa",   "position": (1.0, 2.0, 0.0), "bbox": (2.0, 1.0, 1.0), "uncertainty": 0.0},
        ]]

    print(f"\nScene 0 objects:")
    for obj in scenes[0]:
        print(f"  {obj['id']}: {obj['label']} @ {obj['position']}")

    qa = generate_qa_from_scanrefer(scenes, config)
    print(f"\nSample QA pairs:")
    for q in qa[:5]:
        print(f"  [{q['scene_id']}] {q['query']}  →  expected_target: {q['target_label']}")
