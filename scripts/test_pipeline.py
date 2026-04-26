
import os
import yaml
import networkx as nx
import json
from src.pipeline.main_pipeline import run_query, print_state_summary

def test():
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    
    # Use environment key as primary
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        config["openai_api_key"] = api_key
    
    print(f"Testing with API Key: {config['openai_api_key'][:8]}...")

    # Load room data
    path = "data/processed/perception/r_2ce102_scene.json"
    if not os.path.exists(path):
        print(f"Scene not found: {path}")
        return
    
    with open(path) as f:
        data = json.load(f)
    
    nodes, edges = data["nodes"], data["edges"]
    G = nx.DiGraph()
    for n in nodes:
        G.add_node(n["id"], **n)
    for e in edges:
        G.add_edge(e["source"], e["target"], relation=e.get("relation", e.get("type")))

    query = "What is to the right of the potted plant?"
    print(f"\nQUERY: {query}")
    
    final_state = run_query(query, G, config)
    print_state_summary(final_state)

if __name__ == "__main__":
    test()
