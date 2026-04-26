"""
STaR Evaluation — compares basic vs STaR-upgraded pipeline.
"""
from __future__ import annotations
import json, os, time
import yaml
import networkx as nx


def run_star_evaluation(config: dict) -> None:
    from src.pipeline.main_pipeline import run_query, print_state_summary
    from src.scene_graph.utils import load_graph
    from src.retrieval.embedder import embed_nodes, load_openai_client

    client = load_openai_client(config)

    # Load dataset
    qa_path = config.get("qa_dataset_path", "data/qa_dataset/qa_dataset.json")
    if os.path.exists(qa_path):
        with open(qa_path) as f:
            dataset = json.load(f)
    else:
        # Fallback synthetic dataset
        dataset = [
            {"question": "What is to the left of the table?", "answer": "chair", "scene": "graph_0000"},
            {"question": "What is above the table?", "answer": "lamp", "scene": "graph_0000"},
            {"question": "What is near the chair?", "answer": "table", "scene": "graph_0000"},
        ]

    # Load graphs
    graphs = {}
    for qa in dataset:
        scene = qa.get("scene", "graph_0000")
        if scene not in graphs:
            path = f"data/processed/{scene}.json"
            if os.path.exists(path):
                g = load_graph(path)
                g = embed_nodes(g, client, config)
                graphs[scene] = g
            else:
                g = nx.DiGraph()
                g.add_node("obj1", label="chair", position=(1.0, 0.0, 1.0))
                g.add_node("obj2", label="table", position=(2.5, 0.0, 1.2))
                g.add_node("obj3", label="lamp", position=(2.5, 1.5, 2.5))
                g.add_edge("obj1", "obj2", relation="left_of", confidence=1.0)
                g.add_edge("obj3", "obj2", relation="above", confidence=0.9)
                g.add_edge("obj1", "obj3", relation="near", confidence=0.8)
                graphs[scene] = g

    results = {"basic": [], "star_rlvr": []}

    for mode in ["basic", "star_rlvr"]:
        print(f"\n{'='*60}")
        print(f"Running pipeline in mode: {mode}")
        print(f"{'='*60}")
        config_copy = {**config, "reasoning": {**config.get("reasoning", {}), "mode": mode}}

        for qa in dataset:
            scene = qa.get("scene", "graph_0000")
            g = graphs.get(scene, list(graphs.values())[0] if graphs else nx.DiGraph())

            start = time.time()
            state = run_query(qa["question"], g, config_copy)
            latency = time.time() - start

            gold = qa["answer"].lower().strip()
            predicted = state.get("answer", "").lower().strip()

            results[mode].append({
                "question": qa["question"],
                "gold": gold,
                "predicted": predicted,
                "correct": predicted == gold,
                "total_reward": state.get("total_reward", 0.0),
                "path_score": state.get("path_score", 0.0),
                "confidence": state.get("confidence", 0.0),
                "verified": state.get("verified", False),
                "latency": latency,
                "self_revisions": sum(1 for s in state.get("reasoning_steps", []) if "[Self-revision" in str(s)),
            })

    # Print comparison table
    print(f"\n{'='*70}")
    print(f"{'METRIC':<30} {'BASIC':>15} {'STaR+RLVR':>15}")
    print(f"{'='*70}")

    for mode in ["basic", "star_rlvr"]:
        r = results[mode]
        n = len(r) or 1
        acc = sum(1 for x in r if x["correct"]) / n
        mean_reward = sum(x["total_reward"] for x in r) / n
        mean_step = sum(x["path_score"] for x in r) / n
        rev_rate = sum(1 for x in r if x["self_revisions"] > 0) / n
        rev_success = sum(1 for x in r if x["self_revisions"] > 0 and x["correct"]) / max(sum(1 for x in r if x["self_revisions"] > 0), 1)

        if mode == "basic":
            print(f"{'answer_accuracy':<30} {acc:>14.1%}")
            print(f"{'mean_total_reward':<30} {mean_reward:>15.3f}")
            print(f"{'mean_step_score':<30} {mean_step:>15.3f}")
            row_basic = {"acc": acc, "reward": mean_reward, "step": mean_step, "rev_rate": rev_rate, "rev_succ": rev_success}
        else:
            print(f"{'answer_accuracy':<30} {row_basic['acc']:>14.1%} {acc:>14.1%}")
            print(f"{'mean_total_reward':<30} {row_basic['reward']:>15.3f} {mean_reward:>14.3f}")
            print(f"{'mean_step_score':<30} {row_basic['step']:>15.3f} {mean_step:>14.3f}")
            print(f"{'self_revision_rate':<30} {row_basic['rev_rate']:>14.1%} {rev_rate:>14.1%}")
            print(f"{'revision_success_rate':<30} {row_basic['rev_succ']:>14.1%} {rev_success:>14.1%}")

    print(f"{'='*70}")

    # Save results
    out_path = "experiments/star_eval_results.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    run_star_evaluation(config)
