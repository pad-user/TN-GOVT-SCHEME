import json
import os
from pathlib import Path
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv(override=True)


def get_neo4j_driver():
    """Create and verify a Neo4j Aura driver instance from environment variables."""
    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    if not all([uri, username, password]):
        raise ValueError(
            "Missing NEO4J_URI, NEO4J_USERNAME, or NEO4J_PASSWORD in .env"
        )

    driver = GraphDatabase.driver(uri, auth=(username, password))
    driver.verify_connectivity()
    return driver


def store_graph_in_neo4j(
    records: list[dict],
    clear_existing: bool = True,
    database: str | None = None,
) -> dict[str, int]:
    """Store extracted entities and relationships into Neo4j Aura."""
    db_name = database or os.getenv("NEO4J_DATABASE") or None
    driver = get_neo4j_driver()

    # Deduplicate entities by (name, entity_type) across chunks
    unique_entities: dict[tuple[str, str], dict] = {}
    unique_rels: list[dict] = []
    seen_rel_keys: set[tuple[str, str, str]] = set()

    for rec in records:
        split_idx = rec.get("split_index")
        source = rec.get("source", "")

        for ent in rec.get("entities", []):
            name = ent.get("name", "").strip()
            etype = ent.get("entity_type", "").strip()
            desc = ent.get("description", "").strip()
            if not name or not etype:
                continue

            key = (name, etype)
            if key not in unique_entities:
                unique_entities[key] = {
                    "name": name,
                    "entity_type": etype,
                    "description": desc,
                    "source": source,
                    "split_indices": [split_idx] if split_idx is not None else [],
                }
            else:
                if desc and not unique_entities[key]["description"]:
                    unique_entities[key]["description"] = desc
                if (
                    split_idx is not None
                    and split_idx not in unique_entities[key]["split_indices"]
                ):
                    unique_entities[key]["split_indices"].append(split_idx)

        for rel in rec.get("relationships", []):
            src = rel.get("source", "").strip()
            rtype = rel.get("relation", "").strip()
            tgt = rel.get("target", "").strip()
            evidence = rel.get("evidence", "").strip()
            if not src or not rtype or not tgt or src == tgt:
                continue

            rel_key = (src, rtype, tgt)
            if rel_key not in seen_rel_keys:
                seen_rel_keys.add(rel_key)
                unique_rels.append(
                    {
                        "source": src,
                        "relation": rtype,
                        "target": tgt,
                        "evidence": evidence,
                        "split_index": split_idx,
                    }
                )

    entities_payload = list(unique_entities.values())

    with driver.session(database=db_name) as session:
        if clear_existing:
            session.run("MATCH (n) DETACH DELETE n").consume()

        session.run(
            """
            UNWIND $entities AS ent
            MERGE (e:Entity {name: ent.name})
            SET e.entity_type = ent.entity_type,
                e.description = ent.description,
                e.source = ent.source,
                e.split_indices = ent.split_indices
            """,
            entities=entities_payload,
        ).consume()

        session.run(
            """
            UNWIND $rels AS rel
            MATCH (a:Entity {name: rel.source})
            MATCH (b:Entity {name: rel.target})
            MERGE (a)-[r:RELATES {type: rel.relation}]->(b)
            SET r.evidence = rel.evidence,
                r.split_index = rel.split_index
            """,
            rels=unique_rels,
        ).consume()

        counts_rec = session.run(
            """
            MATCH (e:Entity)
            OPTIONAL MATCH ()-[r:RELATES]->()
            RETURN count(DISTINCT e) AS node_count, count(r) AS rel_count
            """
        ).single()

    driver.close()
    return {
        "nodes": counts_rec["node_count"] if counts_rec else 0,
        "relationships": counts_rec["rel_count"] if counts_rec else 0,
    }


def query_sample_edges(limit: int = 10, database: str | None = None) -> list[dict]:
    """Read back sample relationships from Neo4j Aura to verify storage."""
    db_name = database or os.getenv("NEO4J_DATABASE") or None
    driver = get_neo4j_driver()
    rows: list[dict] = []

    with driver.session(database=db_name) as session:
        result = session.run(
            """
            MATCH (a:Entity)-[r:RELATES]->(b:Entity)
            RETURN a.name AS source,
                   a.entity_type AS source_type,
                   r.type AS relation,
                   b.name AS target,
                   b.entity_type AS target_type
            LIMIT $limit
            """,
            limit=limit,
        )
        for record in result:
            rows.append(dict(record))

    driver.close()
    return rows


if __name__ == "__main__":
    sample_path = Path("data/step3_graph_sample.json")
    if not sample_path.exists():
        raise FileNotFoundError(
            "Run step3_relationships.py first so data/step3_graph_sample.json exists."
        )

    mapped_records = json.loads(sample_path.read_text(encoding="utf-8"))
    summary = store_graph_in_neo4j(mapped_records, clear_existing=True)
    print(f"Neo4j Aura counts -> Nodes: {summary['nodes']}, Relationships: {summary['relationships']}")

    edges = query_sample_edges(limit=10)
    print("\n--- Sample Graph Edges in Neo4j Aura ---")
    for edge in edges:
        print(
            f"  ({edge['source']}) [{edge['source_type']}] "
            f"-[{edge['relation']}]-> "
            f"({edge['target']}) [{edge['target_type']}]"
        )