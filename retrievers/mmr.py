def get_mmr_retriever(vector_store, k=4, fetch_k=20, lambda_mult=0.5):
    """
    MMR — Maximal Marginal Relevance retriever.
    Balances relevance and diversity.
    fetch_k — how many candidates to fetch first
    lambda_mult — 0 = max diversity, 1 = max relevance, 0.5 = balanced
    """
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": fetch_k,
            "lambda_mult": lambda_mult
        }
    )
    return retriever