"""
PRM-guided beam search over reasoning paths.
Replaces simple BFS expansion from GoT with reward-steered exploration.
"""
from __future__ import annotations
import networkx as nx
import openai

from src.reasoning.rationale_generator import build_graph_context, generate_single_rationale
from src.reasoning.reward_models import score_single_step, score_outcome, compute_total_reward, score_rationale_steps


def beam_search_reasoning(
    query: str,
    graph: nx.DiGraph,
    retrieved_nodes: list[dict],
    client: openai.OpenAI,
    config: dict,
    constraints: list[dict] = None,
) -> dict:
    """PRM-guided beam search over reasoning paths."""
    if constraints is None:
        constraints = []
    
    rc = config.get("reasoning", {})
    B = rc.get("got_beam_width", 4)
    D = rc.get("got_depth", 3)

    ctx = build_graph_context(graph, retrieved_nodes)

    # Initialize beam: each retrieved node is a single-node path
    beam: list[dict] = []
    for n in retrieved_nodes[:B]:
        nid = n.get("id", "")
        beam.append({
            "path": [nid],
            "labels": [n.get("label", "?")],
            "steps": [],
            "step_scores": [],
            "path_score": 0.0,
        })

    # Expand beam D times
    for depth in range(D):
        candidates: list[dict] = []
        for b in beam:
            last_node = b["path"][-1]
            if last_node not in graph:
                candidates.append(b)
                continue

            neighbors = list(graph.successors(last_node)) + list(graph.predecessors(last_node))
            if not neighbors:
                candidates.append(b)
                continue

            for nbr in neighbors:
                if nbr in b["path"]:
                    continue
                nbr_label = graph.nodes[nbr].get("label", "?") if nbr in graph.nodes else "?"

                # Generate one reasoning step for this expansion
                step_query = (
                    f"{query}\nCurrent path: {' → '.join(b['labels'])}. "
                    f"Now considering expanding to {nbr_label}."
                )
                rationale = generate_single_rationale(step_query, ctx, client, config)
                step_text = rationale["steps"][0] if rationale["steps"] else rationale["rationale"]

                # Score the step with PRM
                step_score = score_single_step(step_text, ctx, query, client, config)

                new_entry = {
                    "path": b["path"] + [nbr],
                    "labels": b["labels"] + [nbr_label],
                    "steps": b["steps"] + [step_text],
                    "step_scores": b["step_scores"] + [step_score],
                    "path_score": 0.0,
                }
                # Compute mean PRM across all steps
                totals = [s["total"] for s in new_entry["step_scores"]]
                new_entry["path_score"] = sum(totals) / len(totals) if totals else 0.0
                candidates.append(new_entry)

        # Keep top-B by path_score
        candidates.sort(key=lambda c: c["path_score"], reverse=True)
        beam = candidates[:B]

        # Early stop if all beams end at the same node
        if len(set(b["path"][-1] for b in beam)) == 1:
            break

    # Score outcomes for each beam
    results = []
    for b in beam:
        answer_label = b["labels"][-1] if b["labels"] else "unknown"
        orm = score_outcome(answer_label, query, graph, constraints, client, config)
        prm_agg = {
            "mean_step_score": b["path_score"],
            "min_step_score": min((s["total"] for s in b["step_scores"]), default=0.0),
            "step_scores": b["step_scores"],
            "below_threshold": [],
            "rationale_accepted": True,
        }
        total = compute_total_reward(prm_agg, orm, config)
        results.append({**b, "answer": answer_label, "orm_result": orm, "total_reward": total})

    # Select winner
    results.sort(key=lambda r: r["total_reward"], reverse=True)
    winner = results[0] if results else {
        "path": [], "labels": [], "answer": "unknown", "steps": [],
        "step_scores": [], "path_score": 0.0,
        "orm_result": {"node_exists": False, "relation_correct": False, "path_score": 0.0, "orm_score": 0.0},
        "total_reward": 0.0,
    }

    return {
        "winning_path": winner["path"],
        "winning_labels": winner["labels"],
        "answer": winner["answer"],
        "steps": winner["steps"],
        "step_scores": winner["step_scores"],
        "path_score": winner["path_score"],
        "orm_result": winner["orm_result"],
        "total_reward": winner["total_reward"],
        "all_beams": results,
    }


def print_beam_trace(result: dict) -> None:
    """Human-readable beam search trace."""
    print("\nBEAM SEARCH TRACE")
    print("─" * 50)
    print(f"Winning path: {' → '.join(result['winning_labels'])}")
    print(f"Answer: {result['answer']}")
    print(f"Path score (PRM mean): {result['path_score']:.2f}")
    print(f"ORM score: {result['orm_result']['orm_score']:.2f}")
    print(f"Total reward: {result['total_reward']:.2f}")
    print("\nStep breakdown:")
    for i, (step, sc) in enumerate(zip(result["steps"], result["step_scores"])):
        print(f"  Step {i+1} [score {sc['total']:.2f}]: {step[:80]}...")
        print(f"    → grounded:{sc.get('grounded',0)} logical:{sc.get('logical',0)} progressive:{sc.get('progressive',0)}")
    if len(result.get("all_beams", [])) > 1:
        print("\nRejected beams:")
        for b in result["all_beams"][1:]:
            print(f"  {' → '.join(b['labels'])} (reward {b['total_reward']:.2f})")
    print("─" * 50)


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
    g.add_node("obj3", label="lamp",  position=(2.5, 1.5, 2.5))
    g.add_edge("obj1", "obj2", relation="left_of", confidence=1.0)
    g.add_edge("obj3", "obj2", relation="above", confidence=0.9)
    g.add_edge("obj1", "obj3", relation="near", confidence=0.8)

    queries = [
        "What is to the left of the table?",
        "What is above the table?",
        "What is near the chair?",
    ]
    retrieved = [{"id": "obj1", "label": "chair"}, {"id": "obj2", "label": "table"}, {"id": "obj3", "label": "lamp"}]

    for q in queries:
        print(f"\n{'='*60}")
        print(f"Query: {q}")
        result = beam_search_reasoning(q, g, retrieved, client, config)
        print_beam_trace(result)
