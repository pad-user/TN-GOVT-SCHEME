import json
import os
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from step1_loader import load_scheme_documents, split_scheme_documents

load_dotenv()

EntityType = Literal[
    "SCHEME",
    "ELIGIBILITY",
    "BENEFIT",
    "TARGET_GROUP",
    "DEPARTMENT",
    "DOCUMENT",
]


class ExtractedEntity(BaseModel):
    """A single entity found in a scheme chunk."""

    name: str = Field(description="Concise, canonical entity name from the text")
    entity_type: EntityType = Field(
        description=(
            "One of SCHEME, ELIGIBILITY, BENEFIT, TARGET_GROUP, DEPARTMENT, or DOCUMENT"
        )
    )
    description: str = Field(
        default="",
        description="Brief factual context from the chunk if stated",
    )


class EntityExtractionResult(BaseModel):
    """Collection of entities extracted from one chunk."""

    entities: list[ExtractedEntity] = Field(default_factory=list)


def get_entity_extractor(model_name: str = "gpt-4o-mini"):
    """Build a LangChain chain that returns validated EntityExtractionResult objects."""
    llm = ChatOpenAI(model=model_name, temperature=0)
    structured_llm = llm.with_structured_output(EntityExtractionResult)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You extract knowledge graph entities from Tamil Nadu government scheme text.\n"
                    "Allowed entity_type values ONLY:\n"
                    "- SCHEME: government schemes, missions, subsidies, or programs\n"
                    "- ELIGIBILITY: qualification rules, income/land/age/status criteria\n"
                    "- BENEFIT: financial aid, seeds, inputs, training, subsidies, or support provided\n"
                    "- TARGET_GROUP: intended beneficiaries (e.g., farmers, asset-less persons, micro enterprises)\n"
                    "- DEPARTMENT: government ministries or departments\n"
                    "- DOCUMENT: certificates, IDs, applications, or required records\n\n"
                    "Rules:\n"
                    "1. Only extract entities explicitly supported by the text chunk.\n"
                    "2. Do not invent eligibility rules, departments, or documents if not present.\n"
                    "3. Normalize whitespace and avoid duplicate entity names within the same chunk."
                ),
            ),
            (
                "human",
                "Source metadata: {metadata}\n\nText chunk:\n{chunk_text}",
            ),
        ]
    )

    return prompt | structured_llm


def extract_entities_from_docs(
    docs: list[Document],
    model_name: str = "gpt-4o-mini",
    limit: int | None = None,
) -> list[dict]:
    """Run entity extraction across chunk Documents and attach source metadata."""
    chain = get_entity_extractor(model_name=model_name)
    target_docs = docs[:limit] if limit is not None else docs
    results: list[dict] = []

    for idx, doc in enumerate(target_docs):
        meta_summary = {
            "source": doc.metadata.get("source"),
            "split_index": doc.metadata.get("split_index", idx),
        }
        try:
            parsed: EntityExtractionResult = chain.invoke(
                {
                    "metadata": json.dumps(meta_summary),
                    "chunk_text": doc.page_content,
                }
            )
            entities = [ent.model_dump() for ent in parsed.entities]
        except Exception as exc:
            print(f"[Warning] Failed entity extraction on chunk {idx}: {exc}")
            entities = []

        results.append(
            {
                "split_index": doc.metadata.get("split_index", idx),
                "source": doc.metadata.get("source"),
                "chunk_preview": doc.page_content[:160],
                "entities": entities,
            }
        )

    return results


if __name__ == "__main__":
    raw_docs = load_scheme_documents()
    chunked_docs = split_scheme_documents(raw_docs)

    # Test on chunks 3 and 4 first (or first 6 chunks) before running all chunks
    sample_records = extract_entities_from_docs(chunked_docs, limit=6)

    out_path = Path("data/step2_entities_sample.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sample_records, indent=2), encoding="utf-8")

    total_entities = sum(len(r["entities"]) for r in sample_records)
    print(f"Processed {len(sample_records)} chunk(s), extracted {total_entities} entity mention(s).")
    for rec in sample_records[3:5]:
        print(f"\n--- Chunk split_index={rec['split_index']} ---")
        for ent in rec["entities"]:
            print(f"  [{ent['entity_type']}] {ent['name']}")