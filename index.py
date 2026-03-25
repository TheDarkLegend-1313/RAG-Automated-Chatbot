import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from rag.embeddings import get_embeddings

def ingest():
    docs = []

    for file in os.listdir("data"):
        if file.endswith(".txt"):
            loader = TextLoader(f"data/{file}", encoding="utf-8")
            docs.extend(loader.load())

    splitter = CharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    split_docs = splitter.split_documents(docs)

    db = FAISS.from_documents(split_docs, get_embeddings())
    db.save_local("vectorstore")

    print("✅ Ingestion complete!")

if __name__ == "__main__":
    ingest()