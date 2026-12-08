import os
from typing import Literal
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from step4_neo4j_store import get_neo4j_driver
from step5_networkx_store import load_graphml, search_networkx_context

load_dotenv(override=True)


class SearchKeywords(BaseModel):
    """2 to 5 search terms extracted from a user's question."""

    keywords: list[str] = Field(
        min_length=1,
        max_length=5,
        description="2 to 5 concise keywords or entity terms for graph search",
    )


def extract_search_keywords(question: str, model_name: str = "gpt-4o-mini") -> list[str]:
    """Use LangChain structured output to extract 2-5 search terms from the question."""
    llm = ChatOpenAI(model=model_name, temperature=0)
    structured_llm = llm.with_structured_output(SearchKeywords)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "Extract 2 to 5 concise search keywords from the user's question about "
                    "Tamil Nadu government schemes (such as scheme names, crops, subsidies, "
                    "seeds, target groups, departments, or eligibility terms). "
                    "Return only the keyword list."
                ),
            ),
            ("human", "{question}"),
        ]
    )

    result: SearchKeywords = (prompt | structured_llm).invoke({"question": question})
    return [kw.strip() for kw in result.keywords if kw.strip()][:5]


def retrieve_neo4j_context(
    keywords: list[str],
    max_edges: int = 25,
    database: str | None = None,
) -> str:
    """Search Neo4j Aura Entity nodes by case-insensitive keyword and fetch RELATES edges."""
    if not keywords:
        return ""

    db_name = database or os.getenv("NEO4J_DATABASE") or None
    driver = get_neo4j_driver()
    lines: list[str] = []
    seen_edges: set[tuple[str, str, str]] = set()

    with driver.session(database=db_name) as session:
        result = session.run(
            """
            UNWIND $keywords AS kw
            MATCH (e:Entity)
            WHERE toLower(e.name) CONTAINS toLower(kw)
            OPTIONAL MATCH (e)-[r_out:RELATES]->(t:Entity)
            OPTIONAL MATCH (s:Entity)-[r_in:RELATES]->(e)
            RETURN e.name AS matched_entity,
                   e.entity_type AS matched_type,
                   s.name AS in_source,
                   s.entity_type AS in_source_type,
                   r_in.type AS in_rel,
                   t.name AS out_target,
                   t.entity_type AS out_target_type,
                   r_out.type AS out_rel
            LIMIT 100
            """,
            keywords=keywords,
        )

        for row in result:
            if row["out_rel"] and row["out_target"]:
                edge = (row["matched_entity"], row["out_rel"], row["out_target"])
                if edge not in seen_edges:
                    seen_edges.add(edge)
                    lines.append(
                        f"({row['matched_entity']}) [{row['matched_type']}] "
                        f"-[{row['out_rel']}]-> "
                        f"({row['out_target']}) [{row['out_target_type']}]"
                    )

            if row["in_rel"] and row["in_source"]:
                edge = (row["in_source"], row["in_rel"], row["matched_entity"])
                if edge not in seen_edges:
                    seen_edges.add(edge)
                    lines.append(
                        f"({row['in_source']}) [{row['in_source_type']}] "
                        f"-[{row['in_rel']}]-> "
                        f"({row['matched_entity']}) [{row['matched_type']}]"
                    )

            if len(lines) >= max_edges:
                break

    driver.close()
    return "\n".join(lines[:max_edges])


def generate_grounded_answer(
    question: str,
    graph_context: str,
    model_name: str = "gpt-4o-mini",
) -> str:
    """Generate an answer grounded strictly in retrieved knowledge graph context."""
    llm = ChatOpenAI(model=model_name, temperature=0)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are an assistant answering questions about Tamil Nadu government schemes "
                    "using ONLY the provided knowledge graph context.\n"
                    "Rules:\n"
                    "1. Rely strictly on facts present in 'Graph Context'.\n"
                    "2. If the provided context does not contain enough information to answer, "
                    "clearly state that the information is not available in the retrieved graph context.\n"
                    "3. Do not guess or invent scheme benefits, eligibility rules, departments, or documents."
                ),
            ),
            (
                "human",
                "Graph Context:\n{graph_context}\n\nQuestion:\n{question}",
            ),
        ]
    )

    response = (prompt | llm).invoke(
        {
            "graph_context": graph_context if graph_context.strip() else "(No matching graph context found)",
            "question": question,
        }
    )
    return response.content


def ask_kg_rag(
    question: str,
    backend: Literal["neo4j", "networkx"] = "neo4j",
    model_name: str = "gpt-4o-mini",
) -> dict[str, str | list[str]]:
    """Run full KG-RAG retrieval + answer generation using Neo4j Aura or NetworkX."""
    keywords = extract_search_keywords(question, model_name=model_name)

    if backend == "networkx":
        nx_graph = load_graphml("data/tn_schemes_graph.graphml")
        context = search_networkx_context(nx_graph, keywords=keywords)
    else:
        context = retrieve_neo4j_context(keywords=keywords)

    answer = generate_grounded_answer(
        question=question,
        graph_context=context,
        model_name=model_name,
    )
    return {
        "backend": backend,
        "keywords": keywords,
        "context": context,
        "answer": answer,
    }


if __name__ == "__main__":
    test_question = "Which schemes provide seeds or subsidies?"

    for backend in ["neo4j", "networkx"]:
        try:
            out = ask_kg_rag(test_question, backend=backend)
            print(f"\n=== Backend: {backend.upper()} ===")
            print("Keywords:", out["keywords"])
            print("Retrieved Context:\n" + (str(out["context"]) or "(empty)"))
            print("\nGrounded Answer:\n" + str(out["answer"]))
        except Exception as exc:
            print(f"\n=== Backend: {backend.upper()} Failed ===")
            print(exc)