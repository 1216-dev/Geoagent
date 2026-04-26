import networkx as nx

def visualize_graph(graph: nx.DiGraph, output_path: str) -> None:
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 8))
        # Use actual xyz spatial coords
        pos = {n: (d.get("position", (0,0,0))[0], d.get("position", (0,0,0))[1]) for n, d in graph.nodes(data=True)}
        
        z_vals = [d.get("position", (0,0,0))[2] for n, d in graph.nodes(data=True)]
        min_z = min(z_vals) if z_vals else 0
        max_z = max(z_vals) if z_vals else 1
        range_z = max_z - min_z if max_z > min_z else 1
        
        node_sizes = [300 + 700 * ((z - min_z) / range_z) for z in z_vals]
        labels = {n: d.get("label", n) for n, d in graph.nodes(data=True)}
        
        unique_labels = list(set(labels.values()))
        colors = plt.colormaps["tab10"](range(len(unique_labels))) if hasattr(plt, "colormaps") else plt.cm.get_cmap("tab10", len(unique_labels))(range(len(unique_labels)))
        color_map = [colors[unique_labels.index(labels[n])] for n in graph.nodes()]
        
        nx.draw_networkx_nodes(graph, pos, node_size=node_sizes, node_color=color_map, alpha=0.8)
        nx.draw_networkx_edges(graph, pos, alpha=0.5, arrowsize=20)
        nx.draw_networkx_labels(graph, pos, labels=labels, font_size=10, font_family="sans-serif")
        
        edge_labels = {}
        for u, v, data in graph.edges(data=True):
            rel = data.get("relation", "")
            key = (u, v)
            if key in edge_labels:
                edge_labels[key] += f",{rel}"
            else:
                edge_labels[key] = rel
                
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=8)
        
        plt.axis("off")
        plt.tight_layout()
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path)
        plt.close()
    except ImportError:
        print("matplotlib not installed, skipping visualization")

if __name__ == "__main__":
    from src.scene_graph.utils import load_graph
    import os
    if os.path.exists("data/processed/graph_0000.json"):
        g = load_graph("data/processed/graph_0000.json")
        visualize_graph(g, "experiments/graph_0000_vis.png")
        print("Saved graph visualization to experiments/graph_0000_vis.png")
