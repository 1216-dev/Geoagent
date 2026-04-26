"""
Self-revision loop — triggered when the verifier fails.
Based on self-refinement (Madaan et al. 2023).
"""
from __future__ import annotations
import re
import networkx as nx
import openai

from src.reasoning.rationale_generator import build_graph_context, SPATIAL_SYSTEM_PROMPT
from src.reasoning.reward_models import score_rationale_steps

CRITIQUE_PROMPT = """You are a spatial reasoning critic. An AI system gave this answer
to a spatial scene graph query, but a verifier found the answer incorrect.

Query: {query}
Answer given: {answer}
Verifier failure reason: {failure_reason}
Graph context:
{graph_context}

Identify exactly what went wrong in the reasoning. Then provide
a revised step-by-step reasoning chain that corrects the error.
Format your revision identically to the original:
Step 1: ...
Final answer: [corrected label]"""


def identify_failure_reason(verifier_state: dict, graph: nx.DiGraph) -> str:
    """Convert verifier check results into a human-readable failure reason."""
    answer = verifier_state.get("answer", "")
    node_labels = {d.get("label", "").lower() for _, d in graph.nodes(data=True)}

    if answer.lower() not in node_labels:
        return f"Answer '{answer}' does not exist as a node in the scene graph."

    constraints = verifier_state.get("constraints", [])
    for c in constraints:
        rel = c.get("relation", "")
        found = False
        for u, v, ed in graph.edges(data=True):
            if ed.get("relation") == rel:
                u_label = graph.nodes[u].get("label", "").lower()
                v_label = graph.nodes[v].get("label", "").lower()
                if u_label == answer.lower() or v_label == answer.lower():
                    found = True
                    break
        if not found:
            target = c.get("target", "?")
            return f"No edge with relation '{rel}' exists from/to '{answer}' (expected target: '{target}')."

    return f"No graph path connects '{answer}' to the anchor nodes in the query."


def request_revision(
    query: str,
    original_answer: str,
    failure_reason: str,
    graph_context: str,
    client: openai.OpenAI,
    config: dict,
) -> dict:
    """Call LLM with critique prompt to get a revised rationale."""
    model = config.get("chat_model", "gpt-4o")
    prompt = CRITIQUE_PROMPT.format(
        query=query, answer=original_answer,
        failure_reason=failure_reason, graph_context=graph_context,
    )

    # Mock path
    if hasattr(client, "api_key") and client.api_key in ("YOUR_KEY_HERE", None):
        mock = (
            "Step 1: The previous answer was incorrect because the relation was wrong → confidence: high\n"
            "Step 2: Checking graph edges → found correct path → confidence: high\n"
            "Final answer: table"
        )
        steps = [s.strip() for s in re.split(r"Step \d+:", mock) if s.strip() and not s.strip().startswith("Final")]
        answer_match = re.search(r"Final answer:\s*(.+)", mock)
        return {
            "rationale": mock, "steps": steps,
            "answer": answer_match.group(1).strip() if answer_match else "",
            "raw_response": mock,
        }

    try:
        resp = client.chat.completions.create(
            model=model, temperature=0.3,
            messages=[
                {"role": "system", "content": SPATIAL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        raw = resp.choices[0].message.content or ""
    except Exception as e:
        raw = f"Error: {e}"

    step_parts = re.split(r"Step \d+:", raw)
    steps = [s.strip() for s in step_parts if s.strip() and not s.strip().lower().startswith("final")]
    answer_match = re.search(r"Final answer:\s*(.+)", raw, re.IGNORECASE)
    answer = answer_match.group(1).strip() if answer_match else ""

    return {"rationale": raw, "steps": steps, "answer": answer, "raw_response": raw}


def self_revision_loop(
    state: dict,
    client: openai.OpenAI,
    config: dict,
) -> dict:
    """Self-revision loop: critique and revise up to N times."""
    rc = config.get("reasoning", {})
    max_retries = rc.get("self_revision_max", 2)
    threshold = rc.get("prm_threshold", 0.6)
    graph = state.get("graph")

    if not graph or state.get("verified", False):
        return state

    retrieved = state.get("retrieved_nodes", [])
    ctx = build_graph_context(graph, retrieved) if retrieved else ""
    query = state.get("query", "")

    for attempt in range(max_retries):
        failure_reason = identify_failure_reason(state, graph)
        print(f"  Self-revision attempt {attempt+1}/{max_retries}: {failure_reason}")

        revised = request_revision(query, state.get("answer", ""), failure_reason, ctx, client, config)

        # Score revised rationale with PRM
        prm = score_rationale_steps(revised, ctx, query, client, config)

        if prm["rationale_accepted"]:
            # Re-run verification
            from src.agents.verifier import VerifierAgent
            verifier = VerifierAgent(config)
            test_state = {**state, "answer": revised["answer"], "reasoning_steps": revised["steps"]}
            test_state = verifier.run(test_state)

            if test_state.get("verified", False):
                state["answer"] = revised["answer"]
                state["reasoning_steps"] = state.get("reasoning_steps", []) + [
                    f"[Self-revision {attempt+1}] Revised answer to: {revised['answer']}"
                ] + revised["steps"]
                state["verified"] = True
                state["confidence"] = test_state.get("confidence", 0.0)
                print(f"  Self-revision succeeded: {revised['answer']}")
                return state

    # Exhausted retries
    state["answer"] = "uncertain"
    state["confidence"] = 0.0
    state["reasoning_steps"] = state.get("reasoning_steps", []) + [
        f"Self-revision failed after {max_retries} attempts. "
        f"Original failure: {identify_failure_reason(state, graph)}"
    ]
    return state


# ── main ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import yaml
    from src.retrieval.embedder import load_openai_client

    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    client = load_openai_client(config)

    g = nx.DiGraph()
    g.add_node("obj1", label="chair", position=(1.0, 0.0, 1.0))
    g.add_node("obj2", label="table", position=(2.5, 0.0, 1.2))
    g.add_edge("obj1", "obj2", relation="left_of", confidence=1.0)

    # Mock a failing state: answer "sofa" doesn't exist
    state = {
        "query": "What is to the left of the table?",
        "answer": "sofa",
        "graph": g,
        "verified": False,
        "confidence": 0.25,
        "constraints": [{"relation": "left_of", "target": "table"}],
        "reasoning_steps": ["Incorrectly guessed sofa"],
        "retrieved_nodes": [{"id": "obj1", "label": "chair"}, {"id": "obj2", "label": "table"}],
    }

    result = self_revision_loop(state, client, config)
    print(f"\nFinal answer: {result['answer']}")
    print(f"Verified: {result['verified']}")
    print(f"Steps: {result['reasoning_steps']}")
