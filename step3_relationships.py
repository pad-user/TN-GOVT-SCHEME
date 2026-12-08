import json
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from step1_loader import load_scheme_documents, split_scheme_documents
from step2_entities import extract_entities_from_docs

load_dotenv()

RelationType = Literal[
    "PROVIDES",
    "ELIGIBLE_FOR",
    "TARGETS",
    "ADMINISTERED_BY",
    "REQUIRES",
]


class ExtractedRelationship(BaseModel):
    """A directed relationship between two entities in a chunk."""

    source: str = Field(description="Exact entity name from the provided chunk entities")
    relation: RelationType = Field(
        description=(
            "One of PROVIDES, ELIGIBLE_FOR, TARGETS, ADMINISTERED_BY, or REQUIRES"
        )
    )
    target: str = Field(description="Exact target entity name from the provided chunk entities")
    evidence: str = Field(
        default="",
        description="Short phrase from the chunk supporting this relationship",
    )


class RelationshipExtractionResult(BaseModel):
    """Collection of relationships mapped within one chunk."""

    relationships: list[ExtractedRelationship] = Field(default_factory=list)


def get_relationship_mapper(model_name: str = "gpt-4o-mini"):
    """Build a LangChain chain that maps relationships between extracted entities."""
    llm = ChatOpenAI(model=model_name, temperature=0)
    structured_llm = llm.with_structured_output(RelationshipExtractionResult)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You map directed relationships between knowledge graph entities extracted from Tamil Nadu government scheme text.\n"
                    "Allowed relationship types ONLY:\n"
                    "- PROVIDES: a SCHEME or program provides a BENEFIT\n"
                    "- ELIGIBLE_FOR: a TARGET_GROUP or applicant qualifies for a SCHEME or BENEFIT\n"
                    "- TARGETS: a SCHEME or program aims at a TARGET_GROUP\n"
                    "- ADMINISTERED_BY: a SCHEME or program is run/implemented by a DEPARTMENT or agency\n"
                    "- REQUIRES: a SCHEME, BENEFIT, or ELIGIBILITY requires a DOCUMENT or condition\n\n"
                    "Strict Rules:\n"
                    "1. Use ONLY exact entity names listed in 'Available entities'. Do not invent new node names.\n"
                    "2. Only create a relationship if clearly supported by the chunk text or scheme context.\n"
                    "3. Avoid self-loops (source == target) and duplicate triples (source, relation, target)."
                ),
            ),
            (
                "human",
                (
                    "Available entities (JSON):\n{entities_json}\n\n"
                    "Text chunk:\n{chunk_text}"
                ),
            ),
        ]
    )

    return prompt | structured_llm


def map_relationships_for_records(
    entity_records: list[dict],
    chunk_lookup: dict[int, str],
    model_name: str = "gpt-4o-mini",
) -> list[dict]:
    """Map relationships for each chunk record that contains extracted entities."""
    chain = get_relationship_mapper(model_name=model_name)
    enriched_records: list[dict] = []

    for rec in entity_records:
        split_idx = rec["split_index"]
        entities = rec.get("entities", [])
        chunk_text = chunk_lookup.get(split_idx, rec.get("chunk_preview", ""))

        if len(entities) < 2:
            enriched_records.append({**rec, "relationships": []})
            continue

        valid_names = {e["name"] for e in entities}
        try:
            parsed: RelationshipExtractionResult = chain.invoke(
                {
                    "entities_json": json.dumps(entities, ensure_ascii=False),
                    "chunk_text": chunk_text,
                }
            )
            seen_triples: set[tuple[str, str, str]] = set()
            clean_rels: list[dict] = []

            for rel in parsed.relationships:
                triple = (rel.source, rel.relation, rel.target)
                if (
                    rel.source in valid_names
                    and rel.target in valid_names
                    and rel.source != rel.target
                    and triple not in seen_triples
                ):
                    seen_triples.add(triple)
                    clean_rels.append(rel.model_dump())
        except Exception as exc:
            print(f"[Warning] Failed relationship mapping on chunk {split_idx}: {exc}")
            clean_rels = []

        enriched_records.append({**rec, "relationships": clean_rels})

    return enriched_records


if __name__ == "__main__":
    raw_docs = load_scheme_documents()
    chunked_docs = split_scheme_documents(raw_docs)
    chunk_lookup = {
        doc.metadata.get("split_index", i): doc.page_content
        for i, doc in enumerate(chunked_docs)
    }

    entity_records = extract_entities_from_docs(chunked_docs, limit=6)
    mapped_records = map_relationships_for_records(entity_records, chunk_lookup)

    out_path = Path("data/step3_graph_sample.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(mapped_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    total_rels = sum(len(r["relationships"]) for r in mapped_records)
    print(f"Mapped {total_rels} relationship(s) across {len(mapped_records)} chunk(s).")
    for rec in mapped_records[3:5]:
        print(f"\n--- Relationships in chunk split_index={rec['split_index']} ---")
        for rel in rec["relationships"]:
            print(f"  ({rel['source']}) -[{rel['relation']}]-> ({rel['target']})")