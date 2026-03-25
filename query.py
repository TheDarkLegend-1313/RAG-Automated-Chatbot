from rag.retriever import load_vectorstore
from rag.pipeline import rag_pipeline

def main():
    db = load_vectorstore()

    while True:
        query = input("\nAsk something: ")
        if query.lower() in ["exit", "quit"]:
            break

        answer = rag_pipeline(query, db)
        print("\nAnswer:", answer)

if __name__ == "__main__":
    main()