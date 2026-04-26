"""
VerifierAgent — research-grade with 5 checks.
Adds PRM acceptance and reward sufficiency checks.
"""
from __future__ import annotations
import networkx as nx
import yaml


class VerifierAgent:
    def __init__(self, config: dict):
        self.config = config

    def run(self, state: dict) -> dict:
        answer = state.get("answer", "")
        graph = state.get("graph")
        reasoning_steps = state.get("reasoning_steps", [])

        if not graph:
            state["verified"] = False
            state["confidence"] = 0.0
            return state

        # ── Check 1: answer exists as a node label ───────────────
        ans_exists = any(
            d.get("label", "").lower() == answer.lower()
            for n, d in graph.nodes(data=True)
        )

        # ── Check 2: reasoning steps are non-empty ───────────────
        steps_non_empty = len(reasoning_steps) > 0

        # ── Check 3: edge relation validity ──────────────────────
        edge_relation_valid = False
        constraints = state.get("constraints", [])
        if ans_exists and constraints:
            ans_nodes = [
                n for n, d in graph.nodes(data=True)
                if d.get("label", "").lower() == answer.lower()
            ]
            for constraint in constraints:
                rel = constraint.get("relation")
                target_label = constraint.get("target")
                target_nodes = [
                    n for n, d in graph.nodes(data=True)
                    if d.get("label", "").lower() == (target_label or "").lower()
                ]
                match_found = False
                for t_node in target_nodes:
                    for a_node in ans_nodes:
                        for u, v, data in graph.edges((t_node, a_node), data=True):
                            if data.get("relation") == rel:
                                match_found = True
                                break
                        if match_found:
                            break
                    if match_found:
                        break
                if match_found:
                    edge_relation_valid = True
                    break
        elif not constraints:
            edge_relation_valid = True

        # ── Check 4: PRM accepted (step-level quality) ───────────
        rc = self.config.get("reasoning", {})
        prm_threshold = rc.get("prm_threshold", 0.6)
        path_score = state.get("path_score", 1.0)  # default pass for basic mode
        prm_accepted = path_score >= prm_threshold

        # ── Check 5: reward sufficient ───────────────────────────
        total_reward = state.get("total_reward", 1.0)  # default pass for basic mode
        reward_sufficient = total_reward >= 0.5

        # ── Aggregate ────────────────────────────────────────────
        checks = [ans_exists, steps_non_empty, edge_relation_valid, prm_accepted, reward_sufficient]
        passed = sum(1 for c in checks if c)

        state["verified"] = (passed == 5)
        # Confidence = (checks_passed / 5) × total_reward
        state["confidence"] = (float(passed) / 5.0) * total_reward

        return state


if __name__ == "__main__":
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    agent = VerifierAgent(config)
    g = nx.DiGraph()
    g.add_node("obj1", label="chair", position=(1.0, 0.0, 1.0))
    g.add_node("obj2", label="table", position=(2.5, 0.0, 1.2))
    g.add_edge("obj1", "obj2", relation="left_of", confidence=1.0)

    state = {
        "answer": "chair",
        "graph": g,
        "reasoning_steps": ["step 1"],
        "path_score": 0.8,
        "total_reward": 0.85,
    }
    state = agent.run(state)
    print(f"Verified: {state.get('verified')}, Confidence: {state.get('confidence'):.3f}")
