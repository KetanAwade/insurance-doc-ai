from langchain_classic.retrievers.parent_document_retriever import ParentDocumentRetriever
from langchain_classic.storage import InMemoryStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def get_parent_document_retriever(documents, embeddings):
    """
    Parent Document Retriever.
    - Child splitter: small chunks (200 chars) used for searching
    - Parent splitter: larger chunks (1000 chars) returned as context
    - Searches on small chunks, returns big chunks to LLM
    - Better context = better answers
    """
    # Parent splitter — large chunks returned to LLM
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    # Child splitter — small chunks used for searching
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )

    # In-memory store to hold parent chunks
    store = InMemoryStore()

    # Child chunks go into ChromaDB for searching
    child_vectorstore = Chroma(
        collection_name="parent_doc_children",
        embedding_function=embeddings
    )

    retriever = ParentDocumentRetriever(
        vectorstore=child_vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter
    )

    # Add documents — splits into parent and child automatically
    retriever.add_documents(documents)

    return retriever