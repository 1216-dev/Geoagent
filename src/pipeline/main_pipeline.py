"""
Main LangGraph pipeline — upgraded with self-revision node.
Order: decompose → spatial_parse → retrieve → counterfactual → reason → verify → self_revision
"""
from __future__ import annotations
import yaml
import networkx as nx
from typing import Dict, Any

from langgraph.graph import StateGraph, START, END

from src.retrieval.retriever import retrieve
from src.retrieval.embedder import load_openai_client
from src.agents.decomposition import DecompositionAgent
from src.agents.spatial_parser import SpatialParserAgent
from src.agents.reasoning import ReasoningAgent
from src.agents.counterfactual import CounterfactualAgent
from src.agents.verifier import VerifierAgent


def build_pipeline(config: dict):
    agent_decomp = DecompositionAgent(config)
    agent_parse = SpatialParserAgent(config)
    agent_cf = CounterfactualAgent(config)
    agent_reasoning = ReasoningAgent(config)
    agent_verify = VerifierAgent(config)
    client = load_openai_client(config)

    def retrieve_node(state: dict) -> dict:
        print("[Pipeline] Entering Node: Retrieve")
        query = state.get("query", "")
        graph = state.get("graph", nx.DiGraph())
        constraints = state.get("constraints", [])
        retrieved = retrieve(query, graph, client, config, constraints=constraints)
        state["retrieved_nodes"] = retrieved
        print(f"[Pipeline] Retrieved {len(retrieved)} nodes")
        return state

    def reason_node(state: dict) -> dict:
        print("[Pipeline] Entering Node: Reason (STaR/RLVR)")
        res = agent_reasoning.run(state)
        print(f"[Pipeline] Reasoning complete. Answer: {res.get('answer')}")
        return res

    def decompose_node(state: dict) -> dict:
        print("[Pipeline] Entering Node: Decompose")
        res = agent_decomp.run(state)
        print(f"[Pipeline] Decomposed into {len(res.get('sub_questions', []))} sub-Qs")
        return res

    def parse_node(state: dict) -> dict:
        print("[Pipeline] Entering Node: Spatial Parse")
        res = agent_parse.run(state)
        print(f"[Pipeline] Parsed {len(res.get('constraints', []))} constraints")
        return res

    def self_revision_node(state: dict) -> dict:
        """If verified: pass through. If not: run self-revision loop."""
        if state.get("verified", False):
            return state
        print("[Pipeline] Entering Node: Self-Revision")
        from src.reasoning.self_revision import self_revision_loop
        return self_revision_loop(state, client, config)

    workflow = StateGraph(dict)

    workflow.add_node("decompose", decompose_node)
    workflow.add_node("spatial_parse", parse_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("counterfactual", agent_cf.run)
    workflow.add_node("reason", reason_node)
    workflow.add_node("verify", agent_verify.run)
    workflow.add_node("self_revision", self_revision_node)

    workflow.add_edge(START, "decompose")
    workflow.add_edge("decompose", "spatial_parse")
    workflow.add_edge("spatial_parse", "retrieve")
    workflow.add_edge("retrieve", "counterfactual")
    workflow.add_edge("counterfactual", "reason")
    workflow.add_edge("reason", "verify")
    workflow.add_edge("verify", "self_revision")
    workflow.add_edge("self_revision", END)

    app = workflow.compile()
    return app


def run_query(query: str, graph: nx.DiGraph, config: dict) -> dict:
    pipeline = build_pipeline(config)
    client = load_openai_client(config)
    state = {
        "query": query,
        "config": config,
        "graph": graph,
        "client": client,
        "sub_questions": [],
        "constraints": [],
        "retrieved_nodes": [],
        "reasoning_steps": [],
        "answer": "",
        "verified": False,
        "confidence": 0.0,
        # STaR/RLVR fields
        "step_scores": [],
        "path_score": 0.0,
        "orm_result": {},
        "total_reward": 0.0,
        "beam_trace": {},
    }
    final_state = pipeline.invoke(state)
    return final_state


def print_state_summary(state: dict) -> None:
    print(f"QUERY: {state.get('query')}")
    print("SUB-QUESTIONS:")
    for i, sq in enumerate(state.get("sub_questions", [])):
        print(f"  {i+1}. {sq}")
    print("CONSTRAINTS:")
    for c in state.get("constraints", []):
        print(f"  {c}")
    print("TOP RETRIEVED NODES:")
    for n in state.get("retrieved_nodes", [])[:3]:
        print(f"  {n.get('label')} ({n.get('retrieval_score', 0):.4f})")
    print("REASONING STEPS:")
    for i, s in enumerate(state.get("reasoning_steps", [])):
        print(f"  {i+1}. {s}")

    # STaR/RLVR metrics
    step_scores = state.get("step_scores", [])
    if step_scores:
        print("STEP SCORES:")
        for i, ss in enumerate(step_scores):
            print(f"  Step {i+1}: {ss.get('total', 0):.2f} "
                  f"[grounded:{ss.get('grounded', 0)} logical:{ss.get('logical', 0)} "
                  f"progressive:{ss.get('progressive', 0)}]")
        print(f"PRM mean: {state.get('path_score', 0):.2f}  "
              f"ORM: {state.get('orm_result', {}).get('orm_score', 0):.2f}  "
              f"Total reward: {state.get('total_reward', 0):.2f}")

    rev_count = sum(1 for s in state.get("reasoning_steps", []) if "[Self-revision" in str(s))
    print(f"Self-revisions: {rev_count}")

    print(f"ANSWER: {state.get('answer')}")
    print(f"VERIFIED: {state.get('verified')}  CONFIDENCE: {state.get('confidence', 0):.2f}")
    print("-" * 40)


if __name__ == "__main__":
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    from src.scene_graph.utils import load_graph
    from src.retrieval.embedder import embed_nodes
    import os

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

        for q in queries:
            s_final = run_query(q, g, config)
            print_state_summary(s_final)
    else:
        print("Graph not found")
