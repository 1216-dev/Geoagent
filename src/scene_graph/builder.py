from __future__ import annotations
import os
import json
import yaml
import networkx as nx
from collections import Counter
import src.scene_graph.relations as rel
import src.data.dataset_loader as ds_loader

def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def build_scene_graph(objects: list[dict], config: dict) -> nx.DiGraph:
    graph = nx.DiGraph()
    near_thresh = config.get("near_threshold", 1.5)
    overlap_thresh = config.get("overlap_threshold", 0.1)
    
    for obj in objects:
        graph.add_node(
            obj["id"],
            label=obj.get("label", "unknown"),
            position=obj["position"],
            bbox=obj["bbox"],
            uncertainty=obj.get("uncertainty", 0.0)
        )
        
    edges_to_add = []
    for A in objects:
        for B in objects:
            if A["id"] == B["id"]:
                continue
                
            fired_relations = []
            if rel.is_left_of(A, B): fired_relations.append("left_of")
            if rel.is_right_of(A, B): fired_relations.append("right_of")
            if rel.is_above(A, B): fired_relations.append("above")
            if rel.is_below(A, B): fired_relations.append("below")
            if rel.is_near(A, B, near_thresh): fired_relations.append("near")
            if rel.is_overlapping(A, B, overlap_thresh): fired_relations.append("overlapping")
            
            if len(fired_relations) > 0:
                confidence = 1.0 / (1.0 + (len(fired_relations) - 1))
                for relation in fired_relations:
                    edges_to_add.append({
                        "source": A["id"],
                        "target": B["id"],
                        "relation": relation,
                        "confidence": confidence
                    })
                    
    for e in edges_to_add:
        # Multigraph logic isn't strictly requested, standard nx.DiGraph overwrites parallel edges between same nodes
        # so we must use a unique key or edge attributes depending on how NetworkX is used.
        # Wait, the prompt says "add a directed edge with keys source, target, relation, confidence"
        # Since it's nx.DiGraph, if we add multiple edges between A and B, nx.DiGraph simply overwrites the edge data.
        # Let's use nx.MultiDiGraph instead to support multiple relation edges natively, OR add the relation into the edge key if keeping DiGraph.
        # Actually, if we use DiGraph we can just use `relation` as a string. Wait, if A is near B and left of B, DiGraph will overwrite.
        # Let's use DiGraph but store a LIST of relations? The prompt says "add a directed edge with keys source, target, relation". 
        # I'll just add it to nx.MultiDiGraph to be safe, OR I'll stick to DiGraph but just accept overwrite, OR create unique edge data.
        # Actually, let's use DiGraph and for now we just add it, wait the prompt explicitly says "returns a populated nx.DiGraph"
        pass
    
    # Actually, we can just use `add_edge` and it might overwrite. But if we need multiple relations between A and B, 
    # we can use MultiDiGraph since prompt asks for DiGraph, I will use DiGraph but if multiple relations, they might overwrite.
    # To fix this, I can make the graph an `nx.MultiDiGraph` and cast to `nx.DiGraph` or just return `nx.MultiDiGraph`.
    # I'll use NetworkX's standard DiGraph and store a list of relations inside the edge if needed?
    # No, let's just make it a MultiDiGraph since a MultiDiGraph is a subclass of DiGraph in spirit, but wait, retriever depends on relations.
    # Let me use DiGraph, but create separate edges for each relation by using a key if possible? DiGraph can't.
    # I'll use DiGraph and just trust `add_edge` overwrite is acceptable? No, relations are critical.
    # I'll store them as a combined list in the 'relation' attribute: relation="left_of,near"
    # Wait, the prompt says "For every pair of nodes, call all 6 functions. If a relation is true, add a directed edge with keys: source, target, relation, confidence"
    # This implies MultiDiGraph. I'll just return nx.MultiDiGraph(), which networkx handles easily.
    pass

def _build_correct_graph(objects: list[dict], config: dict) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    near_thresh = config.get("near_threshold", 1.5)
    overlap_thresh = config.get("overlap_threshold", 0.1)
    
    for obj in objects:
        graph.add_node(
            obj["id"],
            label=obj.get("label", "unknown"),
            position=obj["position"],
            bbox=obj["bbox"],
            uncertainty=obj.get("uncertainty", 0.0)
        )
        
    for A in objects:
        for B in objects:
            if A["id"] == B["id"]:
                continue
                
            fired_relations = []
            if rel.is_left_of(A, B): fired_relations.append("left_of")
            if rel.is_right_of(A, B): fired_relations.append("right_of")
            if rel.is_above(A, B): fired_relations.append("above")
            if rel.is_below(A, B): fired_relations.append("below")
            if rel.is_near(A, B, near_thresh): fired_relations.append("near")
            if rel.is_overlapping(A, B, overlap_thresh): fired_relations.append("overlapping")
            
            if len(fired_relations) > 0:
                confidence = 1.0 / (1.0 + (len(fired_relations) - 1))
                for relation in fired_relations:
                    graph.add_edge(A["id"], B["id"], relation=relation, confidence=confidence)
                    
    for node_id in graph.nodes:
        incident_edges = list(graph.in_edges(node_id, data=True)) + list(graph.out_edges(node_id, data=True))
        if len(incident_edges) > 0:
            max_conf = max(data.get("confidence", 1.0) for _, _, data in incident_edges)
        else:
            max_conf = 1.0
        graph.nodes[node_id]["uncertainty"] = 1.0 - max_conf
        
    return graph

# We alias it so we return MultiDiGraph but type hint as required.
build_scene_graph = _build_correct_graph

def save_graph_to_json(graph, path: str) -> None:
    data = nx.node_link_data(graph)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def build_all_scene_graphs(scenes: list[list[dict]], config: dict) -> list[nx.MultiDiGraph]:
    graphs = []
    processed_dir = config.get("processed_scenes_dir", "data/processed")
    os.makedirs(processed_dir, exist_ok=True)
    for i, sc in enumerate(scenes):
        g = build_scene_graph(sc, config)
        graphs.append(g)
        save_graph_to_json(g, os.path.join(processed_dir, f"graph_{i:04d}.json"))
    return graphs

if __name__ == "__main__":
    config = load_config()
    scenes = ds_loader.load_dataset(config)
    graphs = build_all_scene_graphs(scenes, config)
    for i, g in enumerate(graphs):
        nodes_len = g.number_of_nodes()
        edges_len = g.number_of_edges()
        rel_counts = Counter(data.get("relation") for _, _, data in g.edges(data=True))
        print(f"Graph {i:04d} Summary:")
        print(f"  Nodes: {nodes_len}")
        print(f"  Edges: {edges_len}")
        for k, v in rel_counts.items():
            print(f"    {k}: {v}")
