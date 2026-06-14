"""
RAG Document QA — Retrieval-Augmented Generation Pipeline
=========================================================
Ingests documents, builds FAISS vector store, retrieves relevant context,
and generates grounded answers using LangChain + Gemini/OpenAI.

Author: Diwakar Patel (https://github.com/diwakar453t)
"""

import os
import argparse
from pathlib import Path
from typing import List, Dict, Optional

# Document processing
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


# ============================================================
# Configuration
# ============================================================
CONFIG = {
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "embedding_model": "models/text-embedding-004",
    "llm_model": "gemini-1.5-pro",
    "top_k": 5,
    "temperature": 0.2,
    "vectorstore_path": "./vectorstore",
}

# ============================================================
# Document Ingestion
# ============================================================
class DocumentIngester:
    """Loads, chunks, and embeds documents into a FAISS vector store."""

    def __init__(self, config: dict = CONFIG):
        self.config = config
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def load_documents(self, input_dir: str) -> List:
        """Load all supported documents from a directory."""
        loaders = []
        input_path = Path(input_dir)

        # PDF files
        pdf_files = list(input_path.glob("*.pdf"))
        for pdf in pdf_files:
            loaders.append(PyPDFLoader(str(pdf)))

        # Text files
        txt_files = list(input_path.glob("*.txt")) + list(input_path.glob("*.md"))
        for txt in txt_files:
            loaders.append(TextLoader(str(txt)))

        documents = []
        for loader in loaders:
            try:
                documents.extend(loader.load())
            except Exception as e:
                print(f"⚠️  Error loading {loader}: {e}")

        print(f"📄 Loaded {len(documents)} document pages from {input_dir}")
        return documents

    def chunk_documents(self, documents: List) -> List:
        """Split documents into overlapping chunks."""
        chunks = self.text_splitter.split_documents(documents)
        print(f"✂️  Created {len(chunks)} chunks (size={self.config['chunk_size']}, overlap={self.config['chunk_overlap']})")
        return chunks

    def build_vectorstore(self, chunks: List, output_dir: str) -> FAISS:
        """Embed chunks and build FAISS vector store."""
        embeddings = GoogleGenerativeAIEmbeddings(
            model=self.config["embedding_model"]
        )
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(output_dir)
        print(f"💾 Saved FAISS index to {output_dir} ({len(chunks)} vectors)")
        return vectorstore


# ============================================================
# RAG Chain
# ============================================================
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant that answers questions based ONLY on the provided context.
If the answer is not in the context, say "I don't have enough information to answer this question."

CONTEXT:
{context}

QUESTION: {question}

INSTRUCTIONS:
- Answer based ONLY on the context above
- Cite specific sections when possible
- If uncertain, state your confidence level
- Be concise but thorough

ANSWER:""",
)


class RAGChain:
    """Retrieval-Augmented Generation pipeline."""

    def __init__(self, vectorstore_path: str, config: dict = CONFIG):
        self.config = config
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=config["embedding_model"]
        )
        self.vectorstore = FAISS.load_local(
            vectorstore_path, self.embeddings,
            allow_dangerous_deserialization=True,
        )
        self.llm = ChatGoogleGenerativeAI(
            model=config["llm_model"],
            temperature=config["temperature"],
        )
        self.chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": config["top_k"], "fetch_k": config["top_k"] * 3},
            ),
            chain_type_kwargs={"prompt": RAG_PROMPT},
            return_source_documents=True,
        )

    def invoke(self, query: str) -> Dict:
        """Process a query through the RAG pipeline."""
        result = self.chain.invoke({"query": query})
        return {
            "answer": result["result"],
            "sources": [
                {
                    "content": doc.page_content[:200] + "...",
                    "metadata": doc.metadata,
                }
                for doc in result.get("source_documents", [])
            ],
            "query": query,
        }


# ============================================================
# CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="RAG Document QA System")
    subparsers = parser.add_subparsers(dest="command")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents")
    ingest_parser.add_argument("--input_dir", required=True, help="Directory with documents")
    ingest_parser.add_argument("--output_dir", default=CONFIG["vectorstore_path"])

    # Query command
    query_parser = subparsers.add_parser("query", help="Query the RAG system")
    query_parser.add_argument("--question", required=True, help="Question to ask")
    query_parser.add_argument("--vectorstore", default=CONFIG["vectorstore_path"])

    args = parser.parse_args()

    if args.command == "ingest":
        ingester = DocumentIngester()
        documents = ingester.load_documents(args.input_dir)
        chunks = ingester.chunk_documents(documents)
        ingester.build_vectorstore(chunks, args.output_dir)
        print("✅ Ingestion complete!")

    elif args.command == "query":
        rag = RAGChain(args.vectorstore)
        result = rag.invoke(args.question)
        print(f"\n❓ Question: {result['query']}")
        print(f"\n💡 Answer: {result['answer']}")
        print(f"\n📚 Sources ({len(result['sources'])}):")
        for i, src in enumerate(result["sources"], 1):
            print(f"  [{i}] {src['content']}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
