import os
from typing import List, Dict, Any
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from config import CHROMA_PERSIST_DIR, EMBEDDING_MODEL, USE_OLLAMA, OPENAI_API_KEY


class RAGEngine:
    """
    Handles PDF/TXT document ingestion, text chunking, embedding generation,
    ChromaDB vector store storage, and semantic similarity retrieval using local HuggingFace embeddings.
    """
    def __init__(self, persist_directory: str = CHROMA_PERSIST_DIR):
        self.persist_directory = persist_directory
        
        if USE_OLLAMA or not OPENAI_API_KEY:
            self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        else:
            self.embeddings = OpenAIEmbeddings(
                model=EMBEDDING_MODEL,
                api_key=OPENAI_API_KEY
            )

        self.vector_store = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name="financial_docs"
        )

    def ingest_file(self, file_path: str) -> int:
        file_ext = os.path.splitext(file_path)[1].lower()
        if file_ext == ".pdf":
            loader = PyPDFLoader(file_path)
            docs = loader.load()
        elif file_ext in [".txt", ".md"]:
            loader = TextLoader(file_path, encoding="utf-8")
            docs = loader.load()
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = text_splitter.split_documents(docs)
        
        for chunk in chunks:
            chunk.metadata["source_name"] = os.path.basename(file_path)

        self.vector_store.add_documents(chunks)
        return len(chunks)

    def search_documents(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        results = self.vector_store.similarity_search_with_score(query, k=k)
        formatted_results = []
        for doc, score in results:
            formatted_results.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source_name", "Uploaded Document"),
                "page": doc.metadata.get("page", 1),
                "score": float(score)
            })
        return formatted_results

    def get_retriever(self, k: int = 4):
        return self.vector_store.as_retriever(search_kwargs={"k": k})

    def list_indexed_sources(self) -> List[str]:
        try:
            get_data = self.vector_store.get()
            if get_data and "metadatas" in get_data and get_data["metadatas"]:
                sources = set(m.get("source_name", "Unknown") for m in get_data["metadatas"] if m)
                return list(sources)
        except Exception:
            pass
        return []
