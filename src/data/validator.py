from __future__ import annotations
import json
import os
from jsonschema import validate, ValidationError

def validate_object(obj: dict) -> tuple[bool, str]:
    """
    Checks that obj has all required keys: id, label, position, bbox.
    Checks position has 3 numeric values.
    Checks bbox has 3 positive numeric values.
    Returns (True, "") if valid, (False, reason_string) if not.
    """
    keys = ["id", "label", "position", "bbox"]
    for k in keys:
        if k not in obj:
            return False, f"Missing key '{k}'"
            
    if len(obj["position"]) != 3 or not all(isinstance(x, (int, float)) for x in obj["position"]):
        return False, "Position must be 3 numeric values"
        
    if len(obj["bbox"]) != 3 or not all(isinstance(x, (int, float)) and x > 0 for x in obj["bbox"]):
        return False, "Bbox must be 3 positive numeric values"
        
    return True, ""

def validate_scene(scene: list[dict]) -> tuple[bool, list[str]]:
    """
    Calls validate_object on each object in scene.
    Returns (all_valid: bool, list of error strings).
    """
    errors = []
    for i, obj in enumerate(scene):
        is_valid, err = validate_object(obj)
        if not is_valid:
            errors.append(f"Object {i} ID {obj.get('id', 'unknown')}: {err}")
    return len(errors) == 0, errors

def validate_dataset(dataset: list[dict]) -> tuple[bool, list[str]]:
    """
    Checks each QA entry has keys: question, answer, type, graph_state, scene_id.
    Checks type is one of: spatial, multi_hop, counterfactual.
    Checks answer is a non-empty string.
    Returns (all_valid: bool, list of error strings).
    """
    errors = []
    keys = ["question", "answer", "type", "graph_state", "scene_id"]
    valid_types = ["spatial", "multi_hop", "counterfactual"]
    for i, entry in enumerate(dataset):
        for k in keys:
            if k not in entry:
                errors.append(f"Entry {i} missing key {k}")
        if "type" in entry and entry["type"] not in valid_types:
            errors.append(f"Entry {i} has invalid type {entry['type']}")
        if "answer" in entry and (not isinstance(entry["answer"], str) or not entry["answer"].strip()):
            errors.append(f"Entry {i} has invalid answer schema")
    return len(errors) == 0, errors

if __name__ == "__main__":
    processed_dir = "data/processed"
    print("Validating scenes...")
    scenes_passed = True
    for fname in os.listdir(processed_dir):
        if fname.startswith("scene_") and fname.endswith(".json"):
            path = os.path.join(processed_dir, fname)
            try:
                with open(path, "r") as f:
                    scene = json.load(f)
                is_valid, errs = validate_scene(scene)
                if not is_valid:
                    scenes_passed = False
                    print(f"Validation failed for {fname}:")
                    for err in errs:
                        print(f"  - {err}")
            except Exception as e:
                print(f"Error loading {fname}: {e}")
                scenes_passed = False
                
    if scenes_passed:
        print("All scenes passed validation!")
        
    qa_path = "data/qa_dataset/qa_dataset.json"
    qa_passed = True
    if os.path.exists(qa_path):
        print("Validating QA dataset...")
        try:
            with open(qa_path, "r") as f:
                qa_data = json.load(f)
            is_valid, errs = validate_dataset(qa_data)
            if not is_valid:
                qa_passed = False
                print("Validation failed for QA dataset:")
                for err in errs:
                    print(f"  - {err}")
            else:
                print("QA dataset passed validation!")
        except Exception as e:
            qa_passed = False
            print(f"Error validating QA dataset: {e}")
    else:
        print(f"QA dataset not found at {qa_path}, skipping validation.")
        
    if scenes_passed and qa_passed:
        print("Done. Zero errors.")
    else:
        print("Validation finished with errors.")
