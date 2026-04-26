from __future__ import annotations
import networkx as nx
import json
import random
import os
import yaml

def generate_spatial_questions(graph: nx.DiGraph) -> list[dict]:
    unique_edges = {}
    for u, v, data in graph.edges(data=True):
        rel = data.get("relation")
        if rel not in unique_edges:
            unique_edges[rel] = []
        unique_edges[rel].append((u, v, rel))
        
    all_edges = []
    for rel, edges in unique_edges.items():
        all_edges.extend(edges)
        
    random.shuffle(all_edges)
    
    questions = []
    while len(questions) < 10 and len(questions) < len(all_edges) * 10:
        q_count = len(questions)
        edge = all_edges[q_count % len(all_edges)]
        u, v, rel = edge
        target_label = graph.nodes[v].get("label", "unknown")
        src_label = graph.nodes[u].get("label", "unknown")
        
        q_text = f"What is {rel} the {target_label}?"
        questions.append({
            "question": q_text,
            "answer": src_label,
            "type": "spatial",
            "graph_state": {"nodes": list(graph.nodes), "edges": list(graph.edges)}
        })
        if len(questions) >= 10:
            break
            
    while len(questions) < 10:
        questions.append({
            "question": "What is near the unknown?",
            "answer": "unknown",
            "type": "spatial",
            "graph_state": {"nodes": [], "edges": []}
        })
    return questions

def generate_multihop_questions(graph: nx.DiGraph) -> list[dict]:
    valid_pairs = []
    for u, v, d1 in graph.edges(data=True):
        if v in graph:
            for v2, w, d2 in graph.out_edges(v, data=True):
                if v2 == v:
                    valid_pairs.append((u, v, w, d1.get("relation"), d2.get("relation")))
                
    random.shuffle(valid_pairs)
    questions = []
    while len(questions) < 7 and len(questions) < len(valid_pairs) * 10:
        idx = len(questions) % max(1, len(valid_pairs))
        if not valid_pairs:
            break
        u, v, w, rel1, rel2 = valid_pairs[idx]
        anchor_label = graph.nodes[w].get("label", "unknown")
        ans_label = graph.nodes[u].get("label", "unknown")
        q_text = f"What is {rel1} the object that is {rel2} the {anchor_label}?"
        questions.append({
            "question": q_text,
            "answer": ans_label,
            "type": "multi_hop",
            "graph_state": {"nodes": list(graph.nodes), "edges": list(graph.edges)}
        })
        if len(questions) >= 7:
            break
            
    while len(questions) < 7:
        questions.append({
            "question": "What is near the object that is near the unknown?",
            "answer": "unknown",
            "type": "multi_hop",
            "graph_state": {"nodes": [], "edges": []}
        })
    return questions

def generate_counterfactual_questions(graph: nx.DiGraph) -> list[dict]:
    degrees = list(graph.degree())
    degrees.sort(key=lambda x: x[1], reverse=True)
    top_3 = [n for n, d in degrees[:3]]
    
    questions = []
    for node in top_3:
        node_label = graph.nodes[node].get("label", "unknown")
        neighbors = list(graph.successors(node)) + list(graph.predecessors(node))
        if not neighbors: continue
        neighbor = random.choice(neighbors)
        neighbor_label = graph.nodes[neighbor].get("label", "unknown")
        
        mod_graph = graph.copy()
        mod_graph.remove_node(node)
        
        nearest_label = "unknown"
        min_dist = float('inf')
        if neighbor in mod_graph:
            n_pos = mod_graph.nodes[neighbor].get("position", (0,0,0))
            for other in mod_graph.nodes:
                if other == neighbor: continue
                o_pos = mod_graph.nodes[other].get("position", (0,0,0))
                import math
                dist = math.sqrt((n_pos[0]-o_pos[0])**2 + (n_pos[1]-o_pos[1])**2 + (n_pos[2]-o_pos[2])**2)
                if dist < min_dist:
                    min_dist = dist
                    nearest_label = mod_graph.nodes[other].get("label", "unknown")
                    
        q_text = f"If the {node_label} is removed, what is nearest to the {neighbor_label}?"
        questions.append({
            "question": q_text,
            "answer": nearest_label,
            "type": "counterfactual",
            "graph_state": {"nodes": list(graph.nodes), "edges": list(graph.edges)}
        })
        if len(questions) >= 3:
            break
            
    while len(questions) < 3:
        questions.append({
            "question": "If the unknown is removed, what is nearest to the unknown?",
            "answer": "unknown",
            "type": "counterfactual",
            "graph_state": {"nodes": [], "edges": []}
        })
    return questions

def save_dataset(entries: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(entries, f, indent=2)

def generate_full_dataset(graph: nx.DiGraph, config: dict) -> list[dict]:
    e1 = generate_spatial_questions(graph)
    e2 = generate_multihop_questions(graph)
    e3 = generate_counterfactual_questions(graph)
    return e1 + e2 + e3

def generate_dataset_from_all_scenes(graphs: list[nx.DiGraph], config: dict) -> list[dict]:
    all_entries = []
    seen_qs = set()
    
    for i, g in enumerate(graphs):
        entries = generate_full_dataset(g, config)
        for e in entries:
            e["scene_id"] = i
            q = e["question"]
            if q not in seen_qs:
                seen_qs.add(q)
                all_entries.append(e)
                
    save_dataset(all_entries, config.get("qa_dataset_path", "data/qa_dataset/qa_dataset.json"))
    
    counts = {"spatial": 0, "multi_hop": 0, "counterfactual": 0}
    for e in all_entries:
        counts[e["type"]] = counts.get(e["type"], 0) + 1
        
    print(f"Total questions generated: {len(all_entries)}")
    for k, v in counts.items():
        print(f"  {k}: {v}")
        
    return all_entries

if __name__ == "__main__":
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    from src.scene_graph.utils import load_graph
    import glob
    graphs = []
    processed_dir = config.get("processed_scenes_dir", "data/processed")
    for path in sorted(glob.glob(os.path.join(processed_dir, "graph_*.json"))):
        graphs.append(load_graph(path))
            
    if graphs:
        entries = generate_dataset_from_all_scenes(graphs, config)
        for typ in ["spatial", "multi_hop", "counterfactual"]:
            for e in entries:
                if e["type"] == typ:
                    print(f"Sample {typ}: {e['question']} -> {e['answer']}")
                    break
