from __future__ import annotations
import json
import yaml
import os
import networkx as nx
from src.scene_graph.utils import load_graph
from src.retrieval.embedder import load_openai_client, embed_nodes
from src.pipeline.main_pipeline import run_query

def run_grid_search(config: dict):
    qa_path = config.get("qa_dataset_path", "data/qa_dataset/qa_dataset.json")
    if not os.path.exists(qa_path):
        print("QA Dataset not found")
        return
    with open(qa_path) as f:
        dataset = json.load(f)[:20]
    
    client = load_openai_client(config)
    graph_path = "data/processed/graph_0000.json"
    g = load_graph(graph_path)
    g = embed_nodes(g, client, config)
    
    best_config = None
    best_score = -1.0
    
    alphas = [0.2, 0.5, 0.8]
    betas = [0.2, 0.5, 0.8]
    gammas = [0.2, 0.5, 0.8]
    
    print("Starting Grid Search...")
    
    for a in alphas:
        for b in betas:
            for gm in gammas:
                config["alpha"] = a
                config["beta"] = b
                config["gamma"] = gm
                
                precisions = []
                for entry in dataset:
                    q = entry["question"]
                    gold = entry["answer"]
                    
                    state = run_query(q, g, config)
                    
                    retrieved_labels = [n.get("label", "") for n in state.get("retrieved_nodes", [])]
                    
                    if not retrieved_labels:
                        precisions.append(0.0)
                        continue
                        
                    match_count = sum(1 for label in retrieved_labels if label.lower() == gold.lower())
                    precisions.append(match_count / len(retrieved_labels))
                    
                avg_p = sum(precisions) / len(precisions) if precisions else 0.0
                print(f"Alpha: {a}, Beta: {b}, Gamma: {gm} -> Precision: {avg_p:.4f}")
                
                if avg_p > best_score:
                    best_score = avg_p
                    best_config = (a, b, gm)
                    
    print(f"Best Config: Alpha={best_config[0]}, Beta={best_config[1]}, Gamma={best_config[2]} with Score={best_score:.4f}")
    
    with open("configs/config.yaml", "r") as f:
        full_config = yaml.safe_load(f)
    full_config["alpha"] = best_config[0]
    full_config["beta"] = best_config[1]
    full_config["gamma"] = best_config[2]
    
    with open("configs/config.yaml", "w") as f:
        yaml.dump(full_config, f, default_flow_style=False)
    print("Updated configs/config.yaml defaults.")

if __name__ == "__main__":
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    run_grid_search(config)
