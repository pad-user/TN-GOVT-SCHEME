import json
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st

from step1_loader import load_scheme_documents, split_scheme_documents
from step2_entities import extract_entities_from_docs
from step3_relationships import map_relationships_for_records
from step4_neo4j_store import store_graph_in_neo4j
from step5_networkx_store import build_networkx_graph, save_graphml
from step6_rag_query import ask_kg_rag

load_dotenv(override=True)

GRAPH_JSON_PATH = Path("data/step3_graph_sample.json")
GRAPHML_PATH = Path("data/tn_schemes_graph.graphml")

st.set_page_config(
    page_title="TN Schemes KG-RAG (LangChain)",
    page_icon="🕸️",
    layout="wide",
)

st.title("Tamil Nadu Government Schemes — Knowledge Graph RAG")
st.caption("LangChain pipeline with Neo4j Aura DB and NetworkX graph backends")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Graph Backend")
    backend_label = st.radio(
        "Select graph store for retrieval",
        options=["Neo4j Aura", "NetworkX"],
        index=0,
    )
    backend_key = "neo4j" if backend_label == "Neo4j Aura" else "networkx"

    st.divider()
    st.header("Pipeline & Rebuild")
    chunk_limit_option = st.selectbox(
        "Chunks to process on rebuild",
        options=["6 (Fast sample)", "15", "All chunks"],
        index=0,
    )
    clear_neo4j = st.checkbox("Clear existing Neo4j nodes on rebuild", value=True)

    if st.button("Scrape & Rebuild Graph", type="primary", use_container_width=True):
        limit = (
            None
            if chunk_limit_option == "All chunks"
            else int(chunk_limit_option.split()[0])
        )
        with st.status("Running KG-RAG ingestion pipeline...", expanded=True) as status:
            st.write("Step 1: Loading and splitting scheme documents...")
            raw_docs = load_scheme_documents()
            chunked_docs = split_scheme_documents(raw_docs)
            chunk_lookup = {
                doc.metadata.get("split_index", i): doc.page_content
                for i, doc in enumerate(chunked_docs)
            }

            st.write("Step 2: Extracting entities with LangChain...")
            entity_records = extract_entities_from_docs(chunked_docs, limit=limit)

            st.write("Step 3: Mapping relationships...")
            mapped_records = map_relationships_for_records(entity_records, chunk_lookup)

            GRAPH_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
            GRAPH_JSON_PATH.write_text(
                json.dumps(mapped_records, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            st.write("Step 4A: Storing graph in Neo4j Aura...")
            neo4j_summary = store_graph_in_neo4j(
                mapped_records, clear_existing=clear_neo4j
            )

            st.write("Step 4B: Building and saving NetworkX graph...")
            nx_graph = build_networkx_graph(mapped_records)
            save_graphml(nx_graph, GRAPHML_PATH)

            status.update(label="Graph rebuild complete", state="complete", expanded=False)

        total_ents = sum(len(r.get("entities", [])) for r in mapped_records)
        total_rels = sum(len(r.get("relationships", [])) for r in mapped_records)
        st.success(
            f"Processed {len(mapped_records)} chunks | "
            f"Extracted {total_ents} entity mentions & {total_rels} relationships | "
            f"Neo4j: {neo4j_summary['nodes']} nodes, {neo4j_summary['relationships']} rels | "
            f"NetworkX: {nx_graph.number_of_nodes()} nodes, {nx_graph.number_of_edges()} edges"
        )

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            with st.expander("View Retrieved Graph Context"):
                st.caption(
                    f"Backend: {msg.get('backend_label', '')} | "
                    f"Keywords: {', '.join(msg.get('keywords', [])) or 'None'}"
                )
                st.code(msg.get("context") or "(No matching graph context found)", language="text")

user_question = st.chat_input(
    f"Ask about Tamil Nadu schemes ({backend_label})..."
)

if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner(f"Querying {backend_label} and generating grounded answer..."):
            try:
                result = ask_kg_rag(user_question, backend=backend_key)
                answer = str(result["answer"])
                keywords = list(result["keywords"])
                context = str(result["context"])
            except Exception as exc:
                answer = f"Error querying `{backend_label}`: {exc}"
                keywords = []
                context = ""

        st.markdown(answer)
        with st.expander("View Retrieved Graph Context"):
            st.caption(f"Backend: {backend_label} | Keywords: {', '.join(keywords) or 'None'}")
            st.code(context or "(No matching graph context found)", language="text")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "backend_label": backend_label,
            "keywords": keywords,
            "context": context,
        }
    )