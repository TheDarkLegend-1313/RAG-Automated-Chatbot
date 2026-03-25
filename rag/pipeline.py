from rag.llm import get_llm

def generate_answer(query, docs):
    llm = get_llm()

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a helpful AI assistant.
Answer ONLY using the provided context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)
    return response.content


def rag_pipeline(query, db):
    from rag.retriever import retrieve

    docs = retrieve(query, db)
    return generate_answer(query, docs)