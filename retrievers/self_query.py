from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_classic.chains.query_constructor.base import AttributeInfo
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from typing import List, Any

class SafeSelfQueryRetriever(BaseRetriever):
    """Wraps SelfQueryRetriever with fallback to similarity search on parse errors."""

    retriever: SelfQueryRetriever
    vector_store: Any
    k: int = 4

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        try:
            docs = self.retriever.invoke(query)
            if not docs:
                raise ValueError("Self Query returned no results — falling back.")
            return docs
        except Exception as e:
            print(f"\n[Self Query fallback] Error: {e}")
            print("Falling back to similarity search.\n")
            return self.vector_store.similarity_search(query, k=self.k)


def get_self_query_retriever(vector_store, llm):
    metadata_field_info = [
        AttributeInfo(
            name="page",
            description="The page number of the document, starting from 0",
            type="integer"
        ),
        AttributeInfo(
            name="source_file",
            description="The name of the PDF file this chunk came from",
            type="string"
        )
    ]

    document_content_description = (
        "Insurance policy document chunks containing coverage details, "
        "terms, conditions, and policy information"
    )

    retriever = SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=vector_store,
        document_contents=document_content_description,
        metadata_field_info=metadata_field_info,
        verbose=True,
        enable_limit=False,
    )

    return SafeSelfQueryRetriever(retriever=retriever, vector_store=vector_store)