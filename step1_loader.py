import os
import warnings
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import requests
import urllib3
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

SCHEME_URL = os.getenv("TN_SCHEME_URL", "https://www.tn.gov.in/scheme_list.php?dep_id=Mg==")


def _parse_html_to_documents(html: str, source_url: str) -> list[Document]:
    """Extract deduplicated scheme rows or content blocks as LangChain Documents."""
    soup = BeautifulSoup(html, "html.parser")
    raw_chunks: list[str] = []

    # Primary: table rows (common for scheme listings)
    for row in soup.select("table tr"):
        cols = [
            col.get_text(" ", strip=True)
            for col in row.select("th, td")
            if col.get_text(" ", strip=True)
        ]
        if cols:
            raw_chunks.append(" | ".join(cols))

    # Fallback: paragraphs and list items inside main/content or full page
    if not raw_chunks:
        for el in soup.select("main p, main li, .content p, .content li, p, li"):
            text = el.get_text(" ", strip=True)
            if len(text) > 30:
                raw_chunks.append(text)

    unique_chunks = list(dict.fromkeys(raw_chunks))
    return [
        Document(
            page_content=chunk,
            metadata={"source": source_url, "chunk_index": idx},
        )
        for idx, chunk in enumerate(unique_chunks)
    ]


def load_scheme_documents(url: str = SCHEME_URL) -> list[Document]:
    """Load scheme page into LangChain Documents, with SSL/requests fallback."""
    try:
        loader = WebBaseLoader(web_paths=[url])
        docs = loader.load()
        if docs and docs[0].page_content.strip():
            parsed = _parse_html_to_documents(docs[0].page_content, url)
            if parsed:
                return parsed
            return docs
    except Exception as exc:
        print(f"[Info] WebBaseLoader fallback triggered: {exc}")

    # Fallback for sites with certificate chain issues
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", urllib3.exceptions.InsecureRequestWarning)
        response = requests.get(url, timeout=25, verify=False)
        response.raise_for_status()

    return _parse_html_to_documents(response.text, url)


def split_scheme_documents(
    docs: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Split long Documents into smaller chunks for clean entity extraction."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " | ", ". ", " "],
    )
    split_docs = splitter.split_documents(docs)

    for idx, doc in enumerate(split_docs):
        doc.metadata["split_index"] = idx
        doc.metadata["char_count"] = len(doc.page_content)

    return split_docs


if __name__ == "__main__":
    loaded_docs = load_scheme_documents()
    chunked_docs = split_scheme_documents(loaded_docs)

    print(f"Loaded documents : {len(loaded_docs)}")
    print(f"Split chunks     : {len(chunked_docs)}")
    print("\n--- Sample Chunks ---")
    for doc in chunked_docs[:5]:
        print(f"[{doc.metadata}] {doc.page_content[:220]}")