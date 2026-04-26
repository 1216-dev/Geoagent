from __future__ import annotations
import os
import json
import numpy as np
import openai
import networkx as nx
import time
import yaml

class MockClient:
    def __init__(self, api_key):
        self.api_key = api_key

def load_openai_client(config: dict) -> openai.OpenAI:
    api_key = config.get("openai_api_key")
    if api_key == "YOUR_KEY_HERE":
        return MockClient(api_key)
    return openai.OpenAI(api_key=api_key)

def embed_text(text: str, client: openai.OpenAI, model: str) -> np.ndarray:
    if client.api_key == "YOUR_KEY_HERE" or client.api_key is None:
        # Mocking to allow test checks when real API key is missing
        np.random.seed(abs(hash(text)) % (2**32))
        vec = np.random.randn(1536)
        vec /= np.linalg.norm(vec)
        return vec
        
    for attempt in range(2):
        try:
            resp = client.embeddings.create(input=[text], model=model)
            return np.array(resp.data[0].embedding)
        except Exception as e:
            if attempt == 0:
                time.sleep(1)
            else:
                raise e
    return np.zeros(1536)

def load_embedding_cache(cache_path: str) -> dict:
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            return json.load(f)
    return {}

def save_embedding_cache(cache: dict, cache_path: str) -> None:
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=2)

def embed_nodes(graph: nx.DiGraph, client: openai.OpenAI, config: dict) -> nx.DiGraph:
    cache_path = config.get("embedding_cache_path", "data/processed/embeddings_cache.json")
    cache = load_embedding_cache(cache_path)
    model = config.get("embedding_model", "text-embedding-3-small")
    
    modified = False
    for node_id, data in graph.nodes(data=True):
        label = data.get("label", "unknown")
        pos = data.get("position", (0, 0, 0))
        # Format string "{label} at position {position}"
        text = f"{label} at position {pos}"
        cache_key = f"{node_id}_{label}"
        
        if cache_key in cache:
            emb = cache[cache_key]
        else:
            emb = embed_text(text, client, model).tolist()
            cache[cache_key] = emb
            modified = True
            
        data["embedding"] = emb
        
    if modified:
        save_embedding_cache(cache, cache_path)
        
    return graph

if __name__ == "__main__":
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    client = load_openai_client(config)
    path = "data/processed/graph_0000.json"
    
    if os.path.exists(path):
        from src.scene_graph.utils import load_graph
        graph = load_graph(path)
        graph = embed_nodes(graph, client, config)
        print(f"Graph loaded and embedded.")
        for node_id, data in graph.nodes(data=True):
            emb_dim = len(data.get("embedding", []))
            print(f"Node: {node_id}, Embedding dimension: {emb_dim}")
    else:
        print(f"Graph {path} not found.")
