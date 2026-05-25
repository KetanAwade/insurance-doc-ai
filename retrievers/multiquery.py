from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_groq import ChatGroq
import os

def get_multiquery_retriever(vector_store, k=4):
    """
    Multi Query retriever.
    LLM generates 3 variations of your question.
    Runs all 3 queries, combines unique results.
    Helps when your phrasing might miss relevant chunks.
    """
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.getenv("GROQ_API_KEY")
    )

    base_retriever = vector_store.as_retriever(
        search_kwargs={"k": k}
    )

    retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm
    )
    return retriever