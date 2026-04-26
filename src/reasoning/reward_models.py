"""
Reward Models — PRM (Process) + ORM (Outcome) + Combined.
Lightman et al. 2023 (PRM), DeepSeek-R1 2025 (RLVR).
"""
from __future__ import annotations
import json, re
import networkx as nx
import openai

PRM_SYSTEM_PROMPT = """You are a step-by-step reasoning evaluator for spatial scene graph queries.
You will be given a reasoning step from an AI system answering a question
about a 3D scene.

Score the step on these criteria:
1. GROUNDED (0-3): Does the step cite a specific object ID and spatial relation
   that exists in the provided graph? 3=explicitly cited with ID, 1=vague reference, 0=hallucinated
2. LOGICAL (0-3): Does the conclusion follow from the cited graph data? 3=airtight, 1=plausible, 0=invalid
3. PROGRESSIVE (0-2): Does this step advance toward the answer without repetition? 2=yes, 0=no

Return ONLY a JSON object:
{"grounded": N, "logical": N, "progressive": N, "total": N, "critique": "one sentence"}
No preamble. Raw JSON only."""


# ── PRM: score a single reasoning step ───────────────────────────────────
def score_single_step(
    step: str,
    graph_context: str,
    query: str,
    client: openai.OpenAI,
    config: dict,
) -> dict:
    """Score one reasoning step via LLM-as-judge."""
    model = config.get("chat_model", "gpt-4o")

    # Mock path
    if hasattr(client, "api_key") and client.api_key in ("YOUR_KEY_HERE", None):
        return {"grounded": 2, "logical": 2, "progressive": 1, "total": 0.625, "critique": "mock score"}

    try:
        resp = client.chat.completions.create(
            model=model, temperature=0.0,
            messages=[
                {"role": "system", "content": PRM_SYSTEM_PROMPT},
                {"role": "user", "content": f"Query: {query}\n\n{graph_context}\n\nReasoning step to evaluate:\n{step}"},
            ],
        )
        raw = resp.choices[0].message.content or ""
        data = json.loads(raw)
        data["total"] = data.get("total", sum(data.get(k, 0) for k in ("grounded", "logical", "progressive"))) / 8.0
        return data
    except Exception:
        return {"grounded": 0, "logical": 0, "progressive": 0, "total": 0.0, "critique": "parse error"}


# ── PRM: score all steps in a rationale ──────────────────────────────────
def score_rationale_steps(
    rationale: dict,
    graph_context: str,
    query: str,
    client: openai.OpenAI,
    config: dict,
) -> dict:
    """Score each step in a rationale and aggregate."""
    rc = config.get("reasoning", {})
    threshold = rc.get("prm_threshold", 0.6)

    step_scores = []
    for step in rationale.get("steps", []):
        sc = score_single_step(step, graph_context, query, client, config)
        step_scores.append(sc)

    totals = [s["total"] for s in step_scores] if step_scores else [0.0]
    mean_score = sum(totals) / len(totals)
    min_score = min(totals)
    below = [i for i, t in enumerate(totals) if t < threshold]

    return {
        "step_scores": step_scores,
        "mean_step_score": mean_score,
        "min_step_score": min_score,
        "below_threshold": below,
        "rationale_accepted": min_score >= threshold,
    }


# ── ORM: verifiable outcome reward (RLVR) ───────────────────────────────
def score_outcome(
    answer: str,
    query: str,
    graph: nx.DiGraph,
    constraints: list[dict],
    client: openai.OpenAI,
    config: dict,
) -> dict:
    """Purely graph-based verifiable reward — no LLM needed."""
    ans_lower = answer.lower().strip()
    node_labels = {d.get("label", "").lower(): n for n, d in graph.nodes(data=True)}

    node_exists = ans_lower in node_labels

    relation_correct = False
    if node_exists and constraints:
        ans_id = node_labels[ans_lower]
        for c in constraints:
            rel = c.get("relation", "")
            for u, v, ed in graph.edges(data=True):
                if ed.get("relation") == rel and (u == ans_id or v == ans_id):
                    relation_correct = True
                    break
            if relation_correct:
                break
    elif not constraints:
        relation_correct = True

    # Path connectivity score
    path_score = 0.0
    if node_exists:
        ans_id = node_labels[ans_lower]
        undirected = graph.to_undirected()
        for n, d in graph.nodes(data=True):
            if n != ans_id:
                try:
                    length = nx.shortest_path_length(undirected, ans_id, n)
                    path_score = max(path_score, 1.0 / (1.0 + length))
                except nx.NetworkXNoPath:
                    pass

    orm_score = 0.4 * float(node_exists) + 0.4 * float(relation_correct) + 0.2 * path_score

    return {
        "node_exists": node_exists,
        "relation_correct": relation_correct,
        "path_score": path_score,
        "orm_score": orm_score,
    }


# ── Combined reward ──────────────────────────────────────────────────────
def compute_total_reward(prm_result: dict, orm_result: dict, config: dict) -> float:
    """Combine PRM step quality + ORM verifiable signal."""
    rc = config.get("reasoning", {})
    return (
        rc.get("prm_step_weight", 0.5) * prm_result.get("mean_step_score", 0.0)
        + rc.get("orm_final_weight", 0.3) * orm_result.get("orm_score", 0.0)
        + rc.get("graph_consistency_weight", 0.2) * orm_result.get("path_score", 0.0)
    )


# ── main ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import yaml
    from src.retrieval.embedder import load_openai_client
    from src.reasoning.rationale_generator import generate_k_rationales, build_graph_context

    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    # Only generate 2 for quick test
    config.setdefault("reasoning", {})["star_k_rationales"] = 2

    client = load_openai_client(config)

    g = nx.DiGraph()
    g.add_node("obj1", label="chair", position=(1.0, 0.0, 1.0))
    g.add_node("obj2", label="table", position=(2.5, 0.0, 1.2))
    g.add_edge("obj1", "obj2", relation="left_of", confidence=1.0)

    retrieved = [{"id": "obj1", "label": "chair"}, {"id": "obj2", "label": "table"}]
    ctx = build_graph_context(g, retrieved)

    rationales = generate_k_rationales("What is to the left of the table?", g, retrieved, client, config)

    for i, r in enumerate(rationales):
        print(f"\n=== Rationale {i+1} (answer: {r['answer']}) ===")
        prm = score_rationale_steps(r, ctx, "What is to the left of the table?", client, config)
        orm = score_outcome(r["answer"], "What is to the left of the table?", g,
                            [{"relation": "left_of", "target": "table"}], client, config)
        total = compute_total_reward(prm, orm, config)
        print(f"  PRM mean: {prm['mean_step_score']:.3f}  ORM: {orm['orm_score']:.3f}  Total: {total:.3f}")
        for j, ss in enumerate(prm["step_scores"]):
            print(f"    Step {j+1}: {ss}")
