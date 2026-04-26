from __future__ import annotations
import networkx as nx
import json
from collections import Counter

def load_graph(path: str) -> nx.MultiDiGraph:
    with open(path, "r") as f:
        data = json.load(f)
    graph = nx.node_link_graph(data)
    # the returned graph type depends on parsing, node_link_graph can restore MultiDiGraph if saved properly.
    return graph

def save_graph(graph, path: str) -> None:
    from src.scene_graph.builder import save_graph_to_json
    save_graph_to_json(graph, path)

def print_graph_summary(graph) -> None:
    nodes = graph.number_of_nodes()
    edges = graph.number_of_edges()
    print(f"Total Nodes: {nodes}")
    print(f"Total Edges: {edges}")
    
    counts = Counter(data.get("relation", "none") for _, _, data in graph.edges(data=True))
    print("Edge Breakdown:")
    for k, v in counts.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    import yaml
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    path = config.get("graph_output_path", "data/processed/scene_graph.json")
    import os
    if os.path.exists(path):
        g = load_graph(path)
        print_graph_summary(g)
    else:
        print(f"Graph file not found at {path}. Try running a single graph or check path.")
        
    # We should also test the synthetic 8-obj graph if we want to follow phase 1 perfectly, but prompt was updated to dataset logic.
    # Wait, the prompt says "load the graph from config path and call print_graph_summary."
    # The first processed builder graph is graph_0000.json, maybe we can load that instead if we are in DS mode.
    path_0 = "data/processed/graph_0000.json"
    if os.path.exists(path_0):
        print(f"Printing summary for {path_0}:")
        g = load_graph(path_0)
        print_graph_summary(g)
