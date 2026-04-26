from __future__ import annotations
import numpy as np
import networkx as nx
import yaml
import os
import openai
from src.retrieval.embedder import embed_text, load_openai_client, embed_nodes

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))

def spatial_match_score(node: dict, constraints: list[dict]) -> float:
    if not constraints:
        return 0.0
        
    # node here contains attributes from the graph
    # we need to check if ANY edge on this node matches a constraint's relation.
    # WAIT! the node dict passed here should have the edges? 
    # Usually `node_data` just has label, position, etc.
    # If the signature is spatial_match_score(node: dict, constraints: list[dict]) -> float, it might need the edges passed in, 
    # or the graph itself, but the prompt signature explicitly sets: `def spatial_match_score(node: dict, constraints: list[dict]) -> float`
    # This implies the node dict has access to its edges. In networkx, node data doesn't contain edges.
    # I should either pass the graph and node_id in, or attach edges to the node dict in `retrieve`.
    # I'll let `retrieve` attach an `incident_edges` list of relations to the node dict.
    incident_relations = node.get("incident_relations", set())
    
    for c in constraints:
        rel = c.get("relation")
        if rel in incident_relations:
            return 1.0
    return 0.0

def graph_distance_score(graph: nx.DiGraph, node_id: str, seed_ids: list[str]) -> float:
    if not seed_ids:
        return 0.0
    min_dist = float('inf')
    
    # We want directed shortest path, usually to or from? The prompt says "shortest path length from node_id to each seed_id".
    for seed_id in seed_ids:
        try:
            dist = nx.shortest_path_length(graph, source=node_id, target=seed_id)
            if dist < min_dist:
                min_dist = dist
        except nx.NetworkXNoPath:
            continue
            
    if min_dist == float('inf'):
        return 0.0
    return 1.0 / (1.0 + min_dist)

def retrieve(
    query: str,
    graph: nx.DiGraph,
    client: openai.OpenAI,
    config: dict,
    constraints: list[dict] = None,
    seed_ids: list[str] = None
) -> list[dict]:
    
    model = config.get("embedding_model", "text-embedding-3-small")
    query_emb = embed_text(query, client, model)
    
    alpha = config.get("alpha", 0.5)
    beta = config.get("beta", 0.3)
    gamma = config.get("gamma", 0.2)
    top_k = config.get("top_k", 5)
    
    results = []
    
    for node_id, data in graph.nodes(data=True):
        node_emb = np.array(data.get("embedding", np.zeros(1536)))
        
        sim = cosine_similarity(query_emb, node_emb)
        
        # Build node dict for spatial_match_score - attach incident relations
        incident_relations = set()
        for _, _, edge_data in graph.in_edges(node_id, data=True):
            incident_relations.add(edge_data.get("relation"))
        for _, _, edge_data in graph.out_edges(node_id, data=True):
            incident_relations.add(edge_data.get("relation"))
            
        node_copy = data.copy()
        node_copy["id"] = node_id
        node_copy["incident_relations"] = incident_relations
        
        sm_score = spatial_match_score(node_copy, constraints or [])
        gd_score = graph_distance_score(graph, node_id, seed_ids or [])
        
        score = alpha * sim + beta * sm_score + gamma * gd_score
        
        out_node = data.copy()
        out_node["id"] = node_id
        out_node["retrieval_score"] = float(score)
        results.append(out_node)
        
    results.sort(key=lambda x: x["retrieval_score"], reverse=True)
    return results[:top_k]

if __name__ == "__main__":
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    client = load_openai_client(config)
    
    from src.scene_graph.utils import load_graph
    
    path = "data/processed/graph_0000.json"
    if os.path.exists(path):
        graph = load_graph(path)
        graph = embed_nodes(graph, client, config)
        
        queries = [
            "What is to the left of the table?",
            "What object is above something near the chair?",
            "Find objects near the sofa"
        ]
        
        for q in queries:
            print(f"--- Query: {q} ---")
            top_nodes = retrieve(q, graph, client, config)
            for i, n in enumerate(top_nodes[:3]):
                print(f" {i+1}. ID: {n.get('id')} | Label: {n.get('label')} | Score: {n.get('retrieval_score'):.4f}")
    else:
        print(f"Graph not found.")
