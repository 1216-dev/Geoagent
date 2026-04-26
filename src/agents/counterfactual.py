from __future__ import annotations
import networkx as nx
import yaml

class CounterfactualAgent:
    def __init__(self, config: dict):
        self.config = config

    def is_triggered(self, state: dict) -> bool:
        return state.get("is_counterfactual", False)

    def run(self, state: dict) -> dict:
        query = state.get("query", "")
        if not self.is_triggered(state):
            return state
            
        graph = state.get("graph")
        constraints = state.get("constraints", [])
        
        target_name = None
        for c in constraints:
            if c.get("relation") == "remove":
                target_name = c.get("target")
                break
                
        if not target_name and graph:
            words = query.lower().split()
            for n, d in graph.nodes(data=True):
                lbl = d.get("label", "").lower()
                if lbl and lbl in query.lower():
                    target_name = lbl
                    break

        if not target_name or not graph:
            return state
            
        mod_graph = graph.copy()
        
        nodes_to_remove = [n for n, d in mod_graph.nodes(data=True) if d.get("label", "").lower() == target_name.lower()]
        for n in nodes_to_remove:
            mod_graph.remove_node(n)
            
        from src.scene_graph.builder import build_scene_graph
        mod_objects = []
        for n, d in mod_graph.nodes(data=True):
            obj = d.copy()
            obj["id"] = n
            mod_objects.append(obj)
            
        if mod_objects:
            mod_graph = build_scene_graph(mod_objects, self.config)
            
        state["modified_graph"] = mod_graph
        state["graph"] = mod_graph
        return state

if __name__ == "__main__":
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    agent = CounterfactualAgent(config)
    g = nx.DiGraph()
    g.add_node("obj1", label="lamp", position=(0,0,0), bbox=(1,1,1))
    g.add_node("obj2", label="table", position=(2,0,0), bbox=(1,1,1))
    g.add_edge("obj1", "obj2", relation="near")
    
    state = {
        "query": "If the lamp is removed, what is left of the table?",
        "graph": g,
        "constraints": []
    }
    edges_before = g.number_of_edges()
    state = agent.run(state)
    edges_after = state["graph"].number_of_edges()
    print(f"Edges before: {edges_before}, Edges after: {edges_after}")
