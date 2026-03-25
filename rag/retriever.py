from langchain_community.vectorstores import FAISS
from rag.embeddings import get_embeddings

def load_vectorstore():
    return FAISS.load_local(
        "vectorstore",
        get_embeddings(),
        allow_dangerous_deserialization=True
    )

def retrieve(query, db, k=3):
    return db.similarity_search(query, k=k)