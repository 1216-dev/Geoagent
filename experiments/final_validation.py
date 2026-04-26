from __future__ import annotations
import yaml
import json
import os
import networkx as nx
from src.retrieval.embedder import load_openai_client, embed_nodes
from src.pipeline.main_pipeline import run_query
from experiments.eval import semantic_match

def run_final_validation(config: dict):
    qa_path = config.get("qa_dataset_path", "data/qa_dataset/qa_dataset.json")
    if not os.path.exists(qa_path):
        print(f"Dataset not found at {qa_path}")
        return
        
    with open(qa_path, "r") as f:
        dataset = json.load(f)
        
    # sample at most 20 questions
    dataset = dataset[:20]
    
    from src.scene_graph.utils import load_graph
    client = load_openai_client(config)
    
    type_counts = {"spatial": 0, "multi_hop": 0, "counterfactual": 0}
    type_correct = {"spatial": 0, "multi_hop": 0, "counterfactual": 0}
    
    model = config.get("embedding_model", "text-embedding-3-small")
    
    for i, entry in enumerate(dataset):
        query = entry["question"]
        gold = entry["answer"]
        q_type = entry["type"]
        scene_id = entry.get("scene_id", 0)
        
        graph_path = os.path.join(config.get("processed_scenes_dir", "data/processed"), f"graph_{scene_id:04d}.json")
        if not os.path.exists(graph_path):
            print(f"Graph {graph_path} not found.")
            continue
            
        g = load_graph(graph_path)
        g = embed_nodes(g, client, config)
        
        state = run_query(query, g, config)
        answer = state.get("answer", "unknown")
        
        sys_match = semantic_match(answer, gold, client, model)
        
        type_counts[q_type] += 1
        if sys_match:
            type_correct[q_type] += 1
            
        # extract winning path from GoT directly? The main_pipeline.py just runs invoke.
        # It doesn't explicitly store 'chain' node ids in state, but reasoning_steps has some info.
        chain = []
        for step in state.get("reasoning_steps", []):
            if "Followed" in step:
                chain.append(step)
                
        print(f"QUERY      : {query}")
        print(f"TYPE       : {q_type}")
        print(f"SUB-Qs     : {state.get('sub_questions', [])}")
        print(f"CONSTRAINTS: {list(state.get('constraints', []))}")
        nodes = [(n.get('label'), round(n.get('retrieval_score', 0), 4)) for n in state.get("retrieved_nodes", [])[:3]]
        print(f"TOP NODES  : {nodes}")
        print(f"CHAIN      : {chain[:1]}... (+{max(0, len(chain)-1)} more)")
        print(f"ANSWER     : {answer}")
        print(f"GOLD       : {gold}")
        print(f"MATCH      : {sys_match}")
        print(f"VERIFIED   : {state.get('verified')}   CONFIDENCE: {state.get('confidence', 0.0):.2f}")
        print("-" * 50)
        
    print("\nFINAL VALIDATION - AGGREGATE ACCURACY")
    for k in type_counts:
        tot = type_counts[k]
        corr = type_correct[k]
        acc = corr/tot if tot > 0 else 0.0
        print(f"{k.ljust(15)} : {acc:.2f} ({corr}/{tot})")

if __name__ == "__main__":
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    run_final_validation(config)
