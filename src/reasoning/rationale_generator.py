"""
STaR (Self-Taught Reasoner) rationale generation.
Zelikman et al. 2022 — generates K candidate rationales,
filters correct ones, builds fine-tuning data.
"""
from __future__ import annotations
import json, os, re
import networkx as nx
import openai

SPATIAL_SYSTEM_PROMPT = """You are a spatial reasoning expert analyzing a 3D scene graph.
You reason step by step. Each step must reference a specific
object ID, a specific spatial relation, and cite why that
relation holds based on 3D position and bounding box data.

Format your reasoning as numbered steps:
Step 1: [what you check] → [what you find] → [confidence: high/medium/low]
Step 2: ...
Final answer: [object label]

Never skip steps. Never make claims not supported by the graph data
you are given. If you are uncertain, say so explicitly in that step."""


# ── graph context builder ────────────────────────────────────────────────
def build_graph_context(graph: nx.DiGraph, retrieved_nodes: list[dict]) -> str:
    """Builds structured text of the relevant graph portion for LLM context."""
    included_ids: set[str] = set()
    for n in retrieved_nodes:
        nid = n.get("id", "")
        included_ids.add(nid)
        # add immediate neighbors
        if nid in graph:
            included_ids.update(graph.successors(nid))
            included_ids.update(graph.predecessors(nid))

    lines = ["SCENE GRAPH CONTEXT", "───────────────────", "Nodes (relevant):"]
    for nid in sorted(included_ids):
        if nid not in graph.nodes:
            continue
        d = graph.nodes[nid]
        label = d.get("label", "?")
        pos = d.get("position", (0, 0, 0))
        bbox = d.get("bbox_3d", d.get("bbox_px", None))
        bbox_str = f"{bbox}" if bbox else "N/A"
        lines.append(f"  [{nid}] label={label} pos=({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f}) bbox={bbox_str}")

    lines.append("")
    lines.append("Edges (between relevant nodes):")
    for u, v, ed in graph.edges(data=True):
        if u in included_ids and v in included_ids:
            rel = ed.get("relation", "?")
            conf = ed.get("confidence", 1.0)
            u_label = graph.nodes[u].get("label", u)
            v_label = graph.nodes[v].get("label", v)
            lines.append(f"  {u_label} --[{rel}, conf={conf:.1f}]--> {v_label}")

    return "\n".join(lines)


# ── single rationale generation ──────────────────────────────────────────
def generate_single_rationale(
    query: str,
    graph_context: str,
    client: openai.OpenAI,
    config: dict
) -> dict:
    """Calls the LLM once and returns a parsed rationale dict."""
    model = config.get("chat_model", "gpt-4o")

    # Mock path for missing API key
    if hasattr(client, "api_key") and client.api_key in ("YOUR_KEY_HERE", None):
        mock_text = (
            "Step 1: Check anchor node positions → found table at (2.5,0,1.2) → confidence: high\n"
            "Step 2: Follow left_of edge from table → chair at (1.0,0,1.0) → confidence: high\n"
            "Final answer: chair"
        )
        steps = [s.strip() for s in re.split(r"Step \d+:", mock_text) if s.strip() and not s.strip().startswith("Final")]
        answer_match = re.search(r"Final answer:\s*(.+)", mock_text)
        return {
            "rationale": mock_text,
            "steps": steps,
            "answer": answer_match.group(1).strip() if answer_match else "",
            "raw_response": mock_text,
        }

    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=0.8,
            messages=[
                {"role": "system", "content": SPATIAL_SYSTEM_PROMPT},
                {"role": "user", "content": f"Query: {query}\n\n{graph_context}"},
            ],
        )
        raw = resp.choices[0].message.content or ""
    except Exception as e:
        raw = f"Error: {e}"

    # Parse steps
    step_parts = re.split(r"Step \d+:", raw)
    steps = [s.strip() for s in step_parts if s.strip() and not s.strip().lower().startswith("final")]

    answer_match = re.search(r"Final answer:\s*(.+)", raw, re.IGNORECASE)
    answer = answer_match.group(1).strip() if answer_match else ""

    return {"rationale": raw, "steps": steps, "answer": answer, "raw_response": raw}


# ── K rationales ─────────────────────────────────────────────────────────
def generate_k_rationales(
    query: str,
    graph: nx.DiGraph,
    retrieved_nodes: list[dict],
    client: openai.OpenAI,
    config: dict,
) -> list[dict]:
    """Generate K diverse rationales for one question."""
    rc = config.get("reasoning", {})
    k = rc.get("star_k_rationales", 8)
    ctx = build_graph_context(graph, retrieved_nodes)

    rationales = []
    for i in range(k):
        r = generate_single_rationale(query, ctx, client, config)
        rationales.append(r)
        print(f"  Rationale {i+1}/{k} generated — answer: {r['answer']}")
    return rationales


# ── filter correct ───────────────────────────────────────────────────────
def filter_correct_rationales(
    rationales: list[dict],
    gold_answer: str,
    graph: nx.DiGraph,
) -> list[dict]:
    """Keep rationales with correct answer that exists in graph."""
    node_labels = {d.get("label", "").lower() for _, d in graph.nodes(data=True)}
    gold = gold_answer.lower().strip()

    correct = []
    for r in rationales:
        ans = r["answer"].lower().strip()
        if ans == gold and ans in node_labels:
            correct.append(r)
    return correct


# ── STaR training example ────────────────────────────────────────────────
def build_star_training_example(query: str, rationale: dict, graph_context: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SPATIAL_SYSTEM_PROMPT},
            {"role": "user", "content": f"Query: {query}\n\n{graph_context}"},
            {"role": "assistant", "content": rationale["rationale"]},
        ]
    }


# ── STaR iteration ───────────────────────────────────────────────────────
def run_star_iteration(
    dataset: list[dict],
    graphs: list[nx.DiGraph],
    client: openai.OpenAI,
    config: dict,
    iteration: int,
) -> tuple[list[dict], float]:
    """One full STaR iteration over the QA dataset."""
    from src.retrieval.retriever import retrieve

    training_examples: list[dict] = []
    correct_count = 0

    for i, qa in enumerate(dataset):
        query = qa["question"]
        gold = qa["answer"]
        g = graphs[min(i, len(graphs) - 1)]

        top_nodes = retrieve(query, g, client, config)
        rationales = generate_k_rationales(query, g, top_nodes, client, config)
        correct = filter_correct_rationales(rationales, gold, g)

        if correct:
            correct_count += 1
            ctx = build_graph_context(g, top_nodes)
            for r in correct:
                training_examples.append(build_star_training_example(query, r, ctx))

    accuracy = correct_count / max(len(dataset), 1)

    out_path = f"data/processed/star_iter_{iteration}_training.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(training_examples, f, indent=2)

    print(f"STaR iteration {iteration}: {len(training_examples)} correct rationales "
          f"from {len(dataset)} questions ({accuracy:.1%} accuracy)")
    return training_examples, accuracy


# ── fine-tune helper ─────────────────────────────────────────────────────
def fine_tune_model(training_examples: list[dict], client: openai.OpenAI, config: dict) -> str:
    rc = config.get("reasoning", {})
    if not rc.get("fine_tune", False):
        print("Fine-tuning disabled. Set fine_tune: true in config "
              "and provide OpenAI fine-tuning access to enable.")
        return config.get("chat_model", "gpt-4o")

    import tempfile, time as _time
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for ex in training_examples:
            f.write(json.dumps(ex) + "\n")
        tmp_path = f.name

    file_obj = client.files.create(file=open(tmp_path, "rb"), purpose="fine-tune")
    job = client.fine_tuning.jobs.create(training_file=file_obj.id, model=config.get("chat_model", "gpt-4o"))

    for _ in range(120):
        status = client.fine_tuning.jobs.retrieve(job.id)
        if status.status == "succeeded":
            return status.fine_tuned_model
        if status.status in ("failed", "cancelled"):
            print(f"Fine-tuning {status.status}")
            return config.get("chat_model", "gpt-4o")
        _time.sleep(30)

    return config.get("chat_model", "gpt-4o")


# ── STaR loop ────────────────────────────────────────────────────────────
def run_star_loop(
    dataset: list[dict],
    graphs: list[nx.DiGraph],
    client: openai.OpenAI,
    config: dict,
) -> list[dict]:
    """Runs multiple STaR self-improvement iterations."""
    rc = config.get("reasoning", {})
    max_iter = rc.get("star_max_iterations", 3)
    min_correct = rc.get("star_min_correct", 0.3)

    best_examples: list[dict] = []
    best_accuracy = 0.0

    for it in range(max_iter):
        examples, acc = run_star_iteration(dataset, graphs, client, config, it)
        if acc > best_accuracy:
            best_accuracy = acc
            best_examples = examples
        if acc >= min_correct and rc.get("fine_tune", False):
            new_model = fine_tune_model(examples, client, config)
            config["chat_model"] = new_model
        if it > 0 and acc <= best_accuracy - 0.01:
            print(f"Early stopping at iteration {it} (no improvement)")
            break

    print(f"\nSTaR loop complete. Best accuracy: {best_accuracy:.1%}")
    return best_examples


# ── main ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import yaml
    from src.retrieval.embedder import load_openai_client

    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)

    client = load_openai_client(config)

    # Build a small test graph
    g = nx.DiGraph()
    g.add_node("obj1", label="chair", position=(1.0, 0.0, 1.0))
    g.add_node("obj2", label="table", position=(2.5, 0.0, 1.2))
    g.add_edge("obj1", "obj2", relation="left_of", confidence=1.0)

    retrieved = [{"id": "obj1", "label": "chair"}, {"id": "obj2", "label": "table"}]
    rationales = generate_k_rationales("What is to the left of the table?", g, retrieved, client, config)

    print(f"\nGenerated {len(rationales)} rationales")
    correct = filter_correct_rationales(rationales, "chair", g)
    print(f"Correct rationales: {len(correct)}")

    for i, r in enumerate(rationales):
        print(f"\n--- Rationale {i+1} ---")
        print(f"Answer: {r['answer']}")
        print(f"Steps: {len(r['steps'])}")
