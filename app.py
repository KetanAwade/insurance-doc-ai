import os
import gradio as gr
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma, FAISS
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

from retrievers.similarity import get_similarity_retriever
from retrievers.mmr import get_mmr_retriever
from retrievers.multiquery import get_multiquery_retriever
from retrievers.parent_document import get_parent_document_retriever
from retrievers.self_query import get_self_query_retriever

# Insurance Doc AI v1.2 — added retriever guide
load_dotenv()

print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("Embedding model ready.")

vector_store = None
all_documents = None
current_vector_store_choice = "ChromaDB"

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert insurance document assistant.
Use only the context below to answer the question.
If the answer is not in the context, say "I could not find this in the uploaded documents."

Context:
{context}

Question: {question}

Answer:"""
)

RETRIEVER_DESCRIPTIONS = {
    "Similarity": "🔍 **Similarity Search** — Finds the top-K most semantically similar chunks to your question. Fast and reliable for most queries.",
    "MMR": "🔀 **MMR (Maximal Marginal Relevance)** — Balances relevance with diversity. Avoids returning near-duplicate chunks. Good for broad questions.",
    "Multi Query": "🧠 **Multi Query** — Uses the LLM to generate multiple variations of your question, then retrieves for each. Best for complex or ambiguous questions.",
    "Parent Document": "📂 **Parent Document** — Retrieves small child chunks for precision matching, but returns the full parent chunk for richer context. Best for detailed answers.",
    "Self Query": "🎯 **Self Query** — Uses the LLM to parse your question into a semantic query + metadata filter (e.g. filter by file or page). ChromaDB only."
}


def load_chunk_embed(files, vector_store_choice):
    global vector_store, all_documents, current_vector_store_choice

    if not files:
        return "⚠️ No files uploaded. Please upload at least one PDF."

    all_docs = []
    for file in files:
        loader = PyPDFLoader(file.name)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source_file"] = os.path.basename(file.name)
        all_docs.extend(docs)

    all_documents = all_docs
    current_vector_store_choice = vector_store_choice

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(all_docs)

    if vector_store_choice == "ChromaDB":
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name="insurance_docs",
            collection_metadata={
                "hnsw:space": "cosine",
                "hnsw:construction_ef": 100,
                "hnsw:M": 16
            }
        )
        store_info = "🗄️ ChromaDB | HNSW cosine similarity"
    else:
        vector_store = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )
        store_info = "⚡ FAISS | In-memory flat index"

    return (
        f"✅ Documents loaded successfully!\n"
        f"📄 Pages: {len(all_docs)}  |  🧩 Chunks: {len(chunks)}  |  {store_info}\n"
        f"📁 Files: {', '.join(os.path.basename(f.name) for f in files)}"
    )


def answer_question(question, retriever_choice):
    global vector_store, all_documents, current_vector_store_choice
    print(f"DEBUG retriever_choice: '{retriever_choice}'")
    if vector_store is None:
        return "⚠️ Please upload and load documents first.", ""

    if not question.strip():
        return "⚠️ Please enter a question.", ""

    if retriever_choice == "Similarity":
        retriever = get_similarity_retriever(vector_store)
    elif retriever_choice == "MMR":
        retriever = get_mmr_retriever(vector_store)
    elif retriever_choice == "Multi Query":
        retriever = get_multiquery_retriever(vector_store)
    elif retriever_choice == "Parent Document":
        retriever = get_parent_document_retriever(all_documents, embeddings)
   
    elif retriever_choice == "Self Query":
     if current_vector_store_choice == "FAISS":
        return "⚠️ Self Query retriever requires ChromaDB. Please reload documents with ChromaDB selected.", ""
        retriever = get_self_query_retriever(vector_store, llm)
     else:
        return "⚠️ Unknown retriever selected.", ""

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt_template
        | llm
        | StrOutputParser()
    )

    answer = chain.invoke(question)

    docs = retriever.invoke(question)
    sources = ""
    seen = set()
    for doc in docs:
        src = f"{doc.metadata.get('source_file')} — page {doc.metadata.get('page')}"
        if src not in seen:
            seen.add(src)
            sources += f"📄 {src}\n"

    return answer, sources.strip()


def reset_all():
    global vector_store, all_documents, current_vector_store_choice
    vector_store = None
    all_documents = None
    current_vector_store_choice = "ChromaDB"
    return None, "ChromaDB", "🔄 Reset complete. Upload new documents to begin.", "", "", "Similarity"


def update_retriever_choices(vector_store_choice):
    if vector_store_choice == "FAISS":
        return gr.Radio(
            choices=["Similarity", "MMR", "Multi Query", "Parent Document"],
            value="Similarity",
            label="Select Retriever"
        ), RETRIEVER_DESCRIPTIONS["Similarity"]
    else:
        return gr.Radio(
            choices=["Similarity", "MMR", "Multi Query", "Parent Document", "Self Query"],
            value="Similarity",
            label="Select Retriever"
        ), RETRIEVER_DESCRIPTIONS["Similarity"]


def show_retriever_description(retriever_choice):
    return RETRIEVER_DESCRIPTIONS.get(retriever_choice, "")


# ── UI ──────────────────────────────────────────────────────────────────────

css = """
.gr-button-primary { background: #1a56db !important; }
.description-box { 
    background: #f0f4ff; 
    border-left: 4px solid #1a56db; 
    padding: 10px 14px; 
    border-radius: 4px;
    font-size: 0.92em;
}
footer { display: none !important; }
"""

with gr.Blocks(title="Insurance Doc AI", css=css, theme=gr.themes.Soft()) as demo:

    # ── Header ──
    gr.Markdown("""
# 🏢 Insurance Doc AI
### Intelligent document Q&A powered by RAG — Built by [Ketan Awade](https://linkedin.com/in/ketan-awade/)
Upload insurance PDFs and ask questions using 5 advanced retrieval techniques.
---
""")

    # ── Step 1: Upload & Load ──
    gr.Markdown("## 📂 Step 1 — Upload & Load Documents")

    with gr.Row():
        with gr.Column(scale=3):
            pdf_input = gr.File(
                label="Upload Insurance PDFs (one or more)",
                file_types=[".pdf"],
                file_count="multiple"
            )
        with gr.Column(scale=1):
            vector_store_radio = gr.Radio(
                choices=["ChromaDB", "FAISS"],
                value="ChromaDB",
                label="Vector Store",
                info="ChromaDB: persistent + Self Query support | FAISS: fast in-memory"
            )

    with gr.Row():
        load_btn = gr.Button("⚡ Load → Chunk → Embed", variant="primary", scale=3)
        reset_btn = gr.Button("🔄 Reset", variant="secondary", scale=1)

    load_output = gr.Textbox(
        label="Status",
        lines=3,
        interactive=False,
        placeholder="Status will appear here after loading..."
    )

    gr.Markdown("---")

    # ── Step 2: Ask ──
    gr.Markdown("## 💬 Step 2 — Ask a Question")

    retriever_radio = gr.Radio(
        choices=["Similarity", "MMR", "Multi Query", "Parent Document", "Self Query"],
        value="Similarity",
        label="Select Retriever"
    )

    with gr.Row():
        retriever_description = gr.Markdown(
            value=RETRIEVER_DESCRIPTIONS["Similarity"]
        )
        gr.HTML(
            '<a href="https://huggingface.co/spaces/ketan201994/insurance-doc-ai/blob/main/RETRIEVER_GUIDE.md" '
            'target="_blank" style="display:inline-block; margin: 8px 0; padding: 8px 16px; '
            'background:#1a56db; color:white; border-radius:6px; text-decoration:none; font-size:0.9em;">'
            '📖 Retriever Guide</a>'
        )
    

    question_input = gr.Textbox(
        label="Your Question",
        placeholder="e.g. What is the deductible amount? | What vehicles are covered? | What exclusions apply?",
        lines=2
    )

    ask_btn = gr.Button("🔍 Ask", variant="primary")

    with gr.Row():
        answer_output = gr.Textbox(label="📝 Answer", lines=8, interactive=False)
        sources_output = gr.Textbox(label="📄 Sources Used", lines=8, interactive=False)

    gr.Markdown("---")

    # ── About ──
    gr.Markdown("""
## ℹ️ About This App

**Insurance Doc AI** is Project 3 in my AI Engineer portfolio — built to demonstrate practical RAG (Retrieval-Augmented Generation) techniques on real-world documents.

| Component | Technology |
|---|---|
| LLM | Groq — Llama 3.1 8B Instant |
| Embeddings | HuggingFace — all-MiniLM-L6-v2 |
| Vector Stores | ChromaDB + FAISS |
| Framework | LangChain |
| UI | Gradio |

**5 Retrieval Strategies demonstrated:**
- **Similarity** — standard semantic search
- **MMR** — diversity-aware retrieval  
- **Multi Query** — LLM-generated query expansion
- **Parent Document** — child chunks retrieved, parent context returned
- **Self Query** — LLM-parsed metadata filtering

Built by **Ketan Awade** | [LinkedIn](https://linkedin.com/in/ketan-awade/) | [GitHub](https://github.com/KetanAwade)
""")

    # ── Events ──
    load_btn.click(
        fn=load_chunk_embed,
        inputs=[pdf_input, vector_store_radio],
        outputs=[load_output]
    )

    reset_btn.click(
        fn=reset_all,
        inputs=[],
        outputs=[pdf_input, vector_store_radio, load_output, answer_output, sources_output, retriever_radio]
    )

    ask_btn.click(
        fn=answer_question,
        inputs=[question_input, retriever_radio],
        outputs=[answer_output, sources_output]
    )

    vector_store_radio.change(
        fn=update_retriever_choices,
        inputs=[vector_store_radio],
        outputs=[retriever_radio, retriever_description]
    )

    retriever_radio.change(
        fn=show_retriever_description,
        inputs=[retriever_radio],
        outputs=[retriever_description]
    )

if __name__ == "__main__":
        demo.launch(
           inbrowser=True,
           share=True     # optional public URL
    )