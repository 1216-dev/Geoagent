from __future__ import annotations
import json
import yaml
import os
import openai
import networkx as nx
from typing import Callable

def semantic_match(answer: str, gold: str, client: openai.OpenAI, model: str) -> bool:
    ans_lower = answer.lower().strip()
    gold_lower = gold.lower().strip()
    if ans_lower == gold_lower:
        return True
    
    if hasattr(client, "api_key") and client.api_key == "YOUR_KEY_HERE":
        return ans_lower in gold_lower or gold_lower in ans_lower

    try:
        from src.retrieval.embedder import embed_text
        from src.retrieval.retriever import cosine_similarity
        import numpy as np
        ans_emb = embed_text(ans_lower, client, model)
        gold_emb = embed_text(gold_lower, client, model)
        return cosine_similarity(ans_emb, gold_emb) >= 0.85
    except Exception:
        return ans_lower in gold_lower or gold_lower in ans_lower

def baseline_no_graph(question: str, graph: nx.DiGraph, config: dict) -> str:
    from src.retrieval.embedder import load_openai_client
    client = load_openai_client(config)
    if hasattr(client, "api_key") and client.api_key == "YOUR_KEY_HERE":
        return "table" 
        
    try:
        resp = client.chat.completions.create(
            model=config.get("chat_model", "gpt-4o"),
            messages=[{"role": "user", "content": question}],
            temperature=0.0
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return "unknown"

def baseline_single_agent(question: str, graph: nx.DiGraph, config: dict) -> str:
    from src.retrieval.embedder import load_openai_client
    from src.retrieval.retriever import retrieve
    client = load_openai_client(config)
    
    top_nodes = retrieve(question, graph, client, config)
    labels = [n.get("label", "unknown") for n in top_nodes]
    context = ", ".join(labels)
    
    if hasattr(client, "api_key") and client.api_key == "YOUR_KEY_HERE":
        return labels[0] if labels else "unknown"
        
    try:
        prompt = f"Context: {context}\nQuestion: {question}"
        resp = client.chat.completions.create(
            model=config.get("chat_model", "gpt-4o"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return "unknown"

def full_system(question: str, graph: nx.DiGraph, config: dict) -> str:
    from src.pipeline.main_pipeline import run_query
    state = run_query(question, graph, config)
    return state.get("answer", "unknown")

def evaluate_system(
    system_name: str,
    run_fn: Callable[[str, nx.DiGraph, dict], str],
    dataset: list[dict],
    graph: nx.DiGraph,
    client: openai.OpenAI,
    config: dict
) -> dict:
    
    results = {
        "system_name": system_name,
        "overall_accuracy": 0.0,
        "multihop_accuracy": 0.0,
        "counterfactual_accuracy": 0.0,
        "retrieval_precision": None
    }
    
    total = len(dataset)
    if total == 0: return results
    
    correct = 0
    mh_total, mh_correct = 0, 0
    cf_total, cf_correct = 0, 0
    
    model = config.get("embedding_model", "text-embedding-3-small")
    
    for entry in dataset:
        q = entry["question"]
        gold = entry["answer"]
        typ = entry["type"]
        
        ans = run_fn(q, graph, config)
        is_match = semantic_match(ans, gold, client, model)
        
        if is_match:
            correct += 1
            if typ == "multi_hop":
                mh_correct += 1
            elif typ == "counterfactual":
                cf_correct += 1
                
        if typ == "multi_hop": mh_total += 1
        elif typ == "counterfactual": cf_total += 1
        
    results["overall_accuracy"] = correct / total
    if mh_total > 0: results["multihop_accuracy"] = mh_correct / mh_total
    if cf_total > 0: results["counterfactual_accuracy"] = cf_correct / cf_total
    
    return results

def print_results_table(results: list[dict]) -> None:
    print("System                  | Overall | Multi-hop | Counterfact. | Retrieval P")
    for r in results:
        name = r["system_name"]
        o_acc = r["overall_accuracy"]
        m_acc = r["multihop_accuracy"]
        c_acc = r["counterfactual_accuracy"]
        rp = r["retrieval_precision"]
        rp_str = f"{rp:.2f}" if rp is not None else "N/A"
        print(f"{name:<23} |  {o_acc:.2f}   |   {m_acc:.2f}    |    {c_acc:.2f}      |    {rp_str}")

def save_results(results: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    from src.scene_graph.utils import load_graph
    from src.retrieval.embedder import load_openai_client, embed_nodes
    
    client = load_openai_client(config)
    path = "data/processed/graph_0000.json"
    if os.path.exists(path):
        g = load_graph(path)
        g = embed_nodes(g, client, config)
        
        qa_path = config.get("qa_dataset_path", "data/qa_dataset/qa_dataset.json")
        with open(qa_path, "r") as f:
            dataset = json.load(f)
            
        dataset = dataset[:10] # limit for tests speed
            
        r1 = evaluate_system("baseline_no_graph", baseline_no_graph, dataset, g, client, config)
        r2 = evaluate_system("baseline_single_agent", baseline_single_agent, dataset, g, client, config)
        r3 = evaluate_system("full_system", full_system, dataset, g, client, config)
        
        res = [r1, r2, r3]
        print_results_table(res)
        save_results(res, config.get("eval_results_path", "experiments/eval_results.json"))
    else:
        print("Graph not found")
