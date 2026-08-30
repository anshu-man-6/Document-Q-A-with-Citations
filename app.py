import os
import tempfile
import streamlit as st
from rag_pipeline import PDFCorpusLoader, ChunkingStrategy, VectorIndex, CitationQASystem

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="DocuCite QA | Grounded RAG with Citations",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .citation-card {
        background-color: #F8FAFC;
        border-left: 4px solid #3B82F6;
        padding: 12px 16px;
        margin-bottom: 10px;
        border-radius: 4px;
        font-size: 0.9rem;
    }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        font-size: 0.75rem;
        font-weight: 600;
        border-radius: 9999px;
        background-color: #E2E8F0;
        color: #334155;
        margin-right: 6px;
    }
    .badge-score {
        background-color: #DCFCE7;
        color: #166534;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Initialize State & Cached Models
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding & Qwen models...")
def load_qa_engine():
    qa_engine = CitationQASystem(model_id="Qwen/Qwen2.5-1.5B-Instruct")
    return qa_engine

@st.cache_resource(show_spinner="Initializing Vector Indexer...")
def get_vector_indexer():
    return VectorIndex(embed_model_name="BAAI/bge-small-en-v1.5")

qa_bot = load_qa_engine()
vector_indexer = get_vector_indexer()

if "indexed" not in st.session_state:
    st.session_state.indexed = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "active_strategy" not in st.session_state:
    st.session_state.active_strategy = "Recursive Structural"

# ---------------------------------------------------------
# Sidebar: Document Upload & Indexing Controls
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Chunking Strategy Selector
    selected_strategy = st.radio(
        "Select Chunking Strategy:",
        ["Recursive Structural (Semantic)", "Fixed-Size Sliding Window"],
        help="Test and compare how sentence/paragraph-aware chunking performs vs fixed word chunks."
    )
    
    st.divider()
    
    st.subheader("📄 Document Corpus")
    uploaded_files = st.file_uploader(
        "Upload PDF documents (50+ pages supported)",
        type=["pdf"],
        accept_multiple_files=True
    )
    
    # Hyperparameter Sliders
    st.subheader("🔍 Retrieval Tuning")
    top_k = st.slider("Top-K Passages", min_value=1, max_value=8, value=3)
    sim_threshold = st.slider("Similarity Cutoff (Threshold)", min_value=0.1, max_value=0.8, value=0.68, step=0.01)
    
    index_btn = st.button("🚀 Index Documents", use_container_width=True, type="primary")

# ---------------------------------------------------------
# Document Ingestion & Index Building
# ---------------------------------------------------------
if index_btn and uploaded_files:
    with st.spinner("Processing PDFs and generating vector embeddings..."):
        temp_dir = tempfile.mkdtemp()
        for uploaded_file in uploaded_files:
            file_path = os.path.join(temp_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        
        # Extract pages
        pages = PDFCorpusLoader.load_pdf_directory(temp_dir)
        
        if not pages:
            st.sidebar.error("Could not extract text from uploaded PDFs.")
        else:
            # Chunking based on selected strategy
            if "Recursive" in selected_strategy:
                chunks = ChunkingStrategy.recursive_semantic_chunks(pages, max_chunk_size=300)
            else:
                chunks = ChunkingStrategy.fixed_sliding_window(pages, chunk_size=300, overlap=50)
            
            # Build Index
            vector_indexer.build(chunks)
            
            st.session_state.indexed = True
            st.session_state.total_pages = len(pages)
            st.session_state.total_chunks = len(chunks)
            st.session_state.active_strategy = selected_strategy
            st.session_state.chat_history = []  # Reset chat on new index
            st.sidebar.success(f"Indexed {len(pages)} pages into {len(chunks)} chunks!")

# ---------------------------------------------------------
# Main Chat & Citation Explorer
# ---------------------------------------------------------
st.markdown('<div class="main-header">📚 DocuCite QA</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Grounded Question Answering with Passages and Verification Citations</div>', unsafe_allow_html=True)

if not st.session_state.indexed:
    st.info("👈 Upload PDF documents in the sidebar and click **'Index Documents'** to start asking questions.")
else:
    # Summary Bar
    col1, col2, col3 = st.columns(3)
    col1.metric("Indexed Pages", st.session_state.get("total_pages", 0))
    col2.metric("Total Chunks", st.session_state.get("total_chunks", 0))
    col3.metric("Active Strategy", st.session_state.get("active_strategy", "N/A"))
    st.divider()

    # Display Chat History
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Display source passages if citations exist
            if message.get("citations"):
                with st.expander(f"🔍 Inspect {len(message['citations'])} Grounded Sources / Citations", expanded=False):
                    for cite in message["citations"]:
                        st.markdown(f"""
                        <div class="citation-card">
                            <div>
                                <span class="badge">[{cite['source_id']}]</span>
                                <span class="badge">Doc: {cite['doc_id']}</span>
                                <span class="badge">Page: {cite['page']}</span>
                                <span class="badge badge-score">Score: {cite['similarity_score']}</span>
                            </div>
                            <p style="margin-top: 8px; font-style: italic; color: #475569;">
                                "...{cite['excerpt']}..."
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

    # Question Input
    if user_query := st.chat_input("Ask a question about the indexed corpus..."):
        # Append user message
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Generate Response
        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant passages & generating grounded response..."):
                response_data = qa_bot.answer_query(
                    query=user_query,
                    index=vector_indexer,
                    top_k=top_k,
                    threshold=sim_threshold
                )
                
                answer_text = response_data["answer"]
                citations = response_data["citations"]

                # Render Answer
                st.markdown(answer_text)

                # Render Citations Dropdown
                if citations:
                    with st.expander(f"🔍 Inspect {len(citations)} Grounded Sources / Citations", expanded=True):
                        for cite in citations:
                            st.markdown(f"""
                            <div class="citation-card">
                                <div>
                                    <span class="badge">[{cite['source_id']}]</span>
                                    <span class="badge">Doc: {cite['doc_id']}</span>
                                    <span class="badge">Page: {cite['page']}</span>
                                    <span class="badge badge-score">Score: {cite['similarity_score']}</span>
                                </div>
                                <p style="margin-top: 8px; font-style: italic; color: #475569;">
                                    "...{cite['excerpt']}..."
                                </p>
                            </div>
                            """, unsafe_allow_html=True)

        # Save assistant message to session history
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer_text,
            "citations": citations
        })