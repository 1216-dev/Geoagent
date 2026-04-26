"""
ReasoningAgent — upgraded with PRM-guided beam search.
Replaces simple constraint traversal with beam_search_reasoning().
"""
from __future__ import annotations
import networkx as nx
import yaml

from src.reasoning.beam_search import beam_search_reasoning, print_beam_trace
from src.reasoning.rationale_generator import build_graph_context
from src.reasoning.reward_models import score_rationale_steps, score_outcome, compute_total_reward


class ReasoningAgent:
    def __init__(self, config: dict):
        self.config = config

    def run(self, state: dict) -> dict:
        retrieved_nodes = state.get("retrieved_nodes", [])
        graph = state.get("graph")
        client = state.get("client")

        if not graph or not retrieved_nodes:
            state["answer"] = "unknown"
            state["reasoning_steps"] = ["No graph or retrieved nodes available"]
            return state

        mode = self.config.get("reasoning", {}).get("mode", "basic")

        # ── basic mode: legacy constraint traversal ──────────────
        if mode == "basic":
            return self._run_basic(state)

        # ── star_rlvr mode: beam search + PRM + ORM ─────────────
        from src.retrieval.embedder import load_openai_client
        if client is None:
            client = load_openai_client(self.config)

        result = beam_search_reasoning(
            query=state.get("query", ""),
            graph=graph,
            retrieved_nodes=retrieved_nodes,
            client=client,
            config=self.config,
            constraints=state.get("constraints", []),
        )

        state["answer"] = result["answer"]
        state["reasoning_steps"] = result["steps"]
        state["step_scores"] = result["step_scores"]
        state["path_score"] = result["path_score"]
        state["orm_result"] = result["orm_result"]
        state["total_reward"] = result["total_reward"]
        state["beam_trace"] = result

        return state

    def _run_basic(self, state: dict) -> dict:
        """Legacy constraint traversal (original implementation)."""
        retrieved_nodes = state.get("retrieved_nodes", [])
        constraints = state.get("constraints", [])
        graph = state.get("graph")
        reasoning_steps = state.get("reasoning_steps", [])

        if not graph or not retrieved_nodes or not constraints:
            state["reasoning_steps"] = reasoning_steps
            state["answer"] = "unknown"
            return state

        candidate_answers = {}
        for constraint in constraints:
            rel = constraint.get("relation")
            matching_sources = []
            for node_data in retrieved_nodes:
                nid = node_data.get("id")
                has_rel = False
                for u, v, edge_data in graph.out_edges(nid, data=True):
                    if edge_data.get("relation") == rel:
                        has_rel = True
                        break
                if has_rel:
                    matching_sources.append(nid)

            if not matching_sources:
                reasoning_steps.append(f"No retrieved nodes match relation {rel}")
                continue

            for src in matching_sources:
                for u, v, edge_data in graph.out_edges(src, data=True):
                    if edge_data.get("relation") == rel:
                        dest_label = graph.nodes[v].get("label", "unknown")
                        conf = edge_data.get("confidence", 1.0)
                        if dest_label not in candidate_answers:
                            candidate_answers[dest_label] = 0.0
                        candidate_answers[dest_label] += conf
                        reasoning_steps.append(
                            f"Followed {rel} from {src} to {v} ({dest_label}) with confidence {conf:.2f}"
                        )

        if candidate_answers:
            best = max(candidate_answers.items(), key=lambda x: x[1])[0]
            state["answer"] = best
        else:
            state["answer"] = "unknown"

        state["reasoning_steps"] = reasoning_steps
        return state


if __name__ == "__main__":
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    agent = ReasoningAgent(config)
    g = nx.DiGraph()
    g.add_node("obj1", label="chair", position=(1.0, 0.0, 1.0))
    g.add_node("obj2", label="table", position=(2.5, 0.0, 1.2))
    g.add_edge("obj1", "obj2", relation="left_of", confidence=1.0)

    from src.retrieval.embedder import load_openai_client
    client = load_openai_client(config)

    state = {
        "query": "What is to the left of the table?",
        "retrieved_nodes": [{"id": "obj1", "label": "chair"}, {"id": "obj2", "label": "table"}],
        "constraints": [{"relation": "left_of", "target": "table"}],
        "graph": g,
        "client": client,
        "reasoning_steps": [],
    }
    state = agent.run(state)
    print(f"Answer: {state['answer']}")
    print(f"Steps: {state.get('reasoning_steps')}")
    print(f"Total reward: {state.get('total_reward', 'N/A')}")
