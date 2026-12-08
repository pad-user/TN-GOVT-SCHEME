import json
from pathlib import Path
import networkx as nx


def build_networkx_graph(records: list[dict]) -> nx.DiGraph:
    """Build a directed NetworkX graph from chunk records with entities and relationships."""
    graph = nx.DiGraph()

    for rec in records:
        split_idx = rec.get("split_index", -1)
        source = rec.get("source", "")

        for ent in rec.get("entities", []):
            name = ent.get("name", "").strip()
            etype = ent.get("entity_type", "").strip()
            desc = ent.get("description", "").strip()
            if not name or not etype:
                continue

            if not graph.has_node(name):
                graph.add_node(
                    name,
                    entity_type=etype,
                    description=desc,
                    source=source,
                )
            else:
                if desc and not graph.nodes[name].get("description"):
                    graph.nodes[name]["description"] = desc

        for rel in rec.get("relationships", []):
            src = rel.get("source", "").strip()
            rtype = rel.get("relation", "").strip()
            tgt = rel.get("target", "").strip()
            evidence = rel.get("evidence", "").strip()
            if not src or not rtype or not tgt or src == tgt:
                continue

            if not graph.has_node(src):
                graph.add_node(src, entity_type="UNKNOWN", description="", source=source)
            if not graph.has_node(tgt):
                graph.add_node(tgt, entity_type="UNKNOWN", description="", source=source)

            if not graph.has_edge(src, tgt):
                graph.add_edge(
                    src,
                    tgt,
                    relation=rtype,
                    evidence=evidence,
                    split_index=split_idx,
                )

    return graph


def save_graphml(graph: nx.DiGraph, path: str | Path = "data/tn_schemes_graph.graphml") -> Path:
    """Persist the NetworkX graph to GraphML for fast local reload."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, out_path)
    return out_path


def load_graphml(path: str | Path = "data/tn_schemes_graph.graphml") -> nx.DiGraph:
    """Load a saved GraphML file back into a NetworkX DiGraph."""
    return nx.read_graphml(Path(path))


def search_networkx_context(graph: nx.DiGraph, keywords: list[str], max_edges: int = 20) -> str:
    """Find matching nodes by case-insensitive keyword and return outgoing/incoming edges."""
    clean_keywords = [k.strip().lower() for k in keywords if k and k.strip()]
    if not clean_keywords:
        return ""

    matched_nodes = [
        node
        for node in graph.nodes
        if any(kw in str(node).lower() for kw in clean_keywords)
    ]

    lines: list[str] = []
    seen_edges: set[tuple[str, str, str]] = set()

    for node in matched_nodes:
        ntype = graph.nodes[node].get("entity_type", "")
        for _, target, attrs in graph.out_edges(node, data=True):
            rel = attrs.get("relation", "RELATES")
            t_type = graph.nodes[target].get("entity_type", "")
            key = (node, rel, target)
            if key not in seen_edges:
                seen_edges.add(key)
                lines.append(f"({node}) [{ntype}] -[{rel}]-> ({target}) [{t_type}]")

        for source, _, attrs in graph.in_edges(node, data=True):
            rel = attrs.get("relation", "RELATES")
            s_type = graph.nodes[source].get("entity_type", "")
            key = (source, rel, node)
            if key not in seen_edges:
                seen_edges.add(key)
                lines.append(f"({source}) [{s_type}] -[{rel}]-> ({node}) [{ntype}]")

        if len(lines) >= max_edges:
            break

    return "\n".join(lines[:max_edges])


if __name__ == "__main__":
    sample_path = Path("data/step3_graph_sample.json")
    if not sample_path.exists():
        raise FileNotFoundError(
            "Run step3_relationships.py first so data/step3_graph_sample.json exists."
        )

    mapped_records = json.loads(sample_path.read_text(encoding="utf-8"))
    nx_graph = build_networkx_graph(mapped_records)
    saved_to = save_graphml(nx_graph)

    print(
        f"NetworkX counts -> Nodes: {nx_graph.number_of_nodes()}, "
        f"Edges: {nx_graph.number_of_edges()}"
    )
    print(f"Saved GraphML to: {saved_to}")

    sample_context = search_networkx_context(nx_graph, keywords=["ISOPOM", "seeds", "subsidy"])
    print("\n--- Sample Keyword Context from NetworkX ---")
    print(sample_context or "(No matching edges)")