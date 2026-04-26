from __future__ import annotations
import networkx as nx
from dataclasses import dataclass, field
import yaml
import numpy as np
from src.agents.reasoning import ReasoningAgent

@dataclass
class ReasoningState:
    graph: nx.DiGraph
    answer: str = ""
    score: float = 0.0
    reasoning_path: list[str] = field(default_factory=list)
    reasoning_steps: list[str] = field(default_factory=list)

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))

def score_path(path: list[str], graph: nx.DiGraph) -> float:
    if len(path) < 2:
        return 0.0
    scores = []
    for i in range(len(path) - 1):
        u = path[i]
        v = path[i+1]
        emb_u = graph.nodes[u].get("embedding")
        emb_v = graph.nodes[v].get("embedding")
        if emb_u is None or emb_v is None:
            return 0.0
        s = cosine_similarity(np.array(emb_u), np.array(emb_v))
        scores.append(s)
    return float(np.mean(scores))

def expand_paths(seed_nodes: list[str], graph: nx.DiGraph, depth: int = 2) -> list[list[str]]:
    all_paths = []
    
    for seed in seed_nodes:
        queue = [(seed, [seed])]
        while queue:
            curr, path = queue.pop(0)
            all_paths.append(path)
            if len(path) <= depth:
                for nxt in graph.successors(curr):
                    if nxt not in path:
                        queue.append((nxt, path + [nxt]))
                        
    # Top-N sampling by score rather than queue index
    scored_paths = []
    for p in all_paths:
        s = score_path(p, graph)
        if len(p) == 1:
            s = 0.5
        scored_paths.append((s, p))
        
    scored_paths.sort(key=lambda x: x[0], reverse=True)
    return [p for s, p in scored_paths[:20]]

def run_got(
    query: str,
    graph: nx.DiGraph,
    retrieved_nodes: list[dict],
    config: dict,
    agent_reasoning: ReasoningAgent
) -> ReasoningState:
    
    seed_nodes = [n["id"] for n in retrieved_nodes[:3]]
    candidate_paths = expand_paths(seed_nodes, graph, depth=2)
    
    scored_states = []
    for path in candidate_paths:
        # Build mock state
        mock_retrieved = []
        for nid in path:
            node_data = graph.nodes[nid].copy()
            node_data["id"] = nid
            mock_retrieved.append(node_data)
            
        mock_state = {
            "query": query,
            "graph": graph,
            "retrieved_nodes": mock_retrieved,
            # using dummy constraints as logic fallback if needed, or rely on reasoning agent
            "constraints": [{"relation": "any", "target": "any"}],
            "reasoning_steps": []
        }
        
        # We need mock relation constraint to let reasoning agent fire?
        # Actually in Phase 3 it says "For each constraint, follow edges...".
        # Since we just passed paths to it, we can formulate fake constraints or let it run.
        # But wait, the standard reasoning agent requires `state.get('constraints')`.
        # To avoid it skipping and returning unknown, I'll pass a valid constraint if we have none.
        
        out_state = agent_reasoning.run(mock_state)
        
        path_score = score_path(path, graph)
        rs = ReasoningState(
            graph=graph,
            answer=out_state.get("answer", ""),
            score=path_score,
            reasoning_path=path,
            reasoning_steps=out_state.get("reasoning_steps", [])
        )
        scored_states.append(rs)
        
    if not scored_states:
        return ReasoningState(graph=graph)
        
    return select_best(scored_states)

def select_best(states: list[ReasoningState]) -> ReasoningState:
    return max(states, key=lambda s: s.score)

if __name__ == "__main__":
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    import os
    from src.scene_graph.utils import load_graph
    from src.retrieval.embedder import embed_nodes, load_openai_client
    from src.retrieval.retriever import retrieve
    
    path = "data/processed/graph_0000.json"
    if os.path.exists(path):
        client = load_openai_client(config)
        g = load_graph(path)
        g = embed_nodes(g, client, config)
        
        queries = [
            "What is to the left of the chair?",
            "What is above the table and near the lamp?",
            "What is behind the object to the left of the sofa?",
            "If the lamp is removed, what is nearest to the table?",
            "What is below the shelf that is to the right of the chair?"
        ]
        
        agent_reasoning = ReasoningAgent(config)
        
        for q in queries:
            print(f"--- Query: {q} ---")
            top_nodes = retrieve(q, g, client, config)
            best_state = run_got(q, g, top_nodes, config, agent_reasoning)
            labels = [g.nodes[nid].get("label", "unknown") for nid in best_state.reasoning_path]
            print(f"Winning path: {best_state.reasoning_path} -> {labels}")
            print(f"Score: {best_state.score:.4f}")
            print(f"Answer: {best_state.answer}")
    else:
        print("Graph not found")
