def get_similarity_retriever(vector_store, k=4):
    """
    Basic similarity retriever.
    Returns top k chunks most similar to the query vector.
    """
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    return retriever