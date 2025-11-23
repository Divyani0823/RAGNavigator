import uuid
import os
import sys
import tempfile
import streamlit as st
from datetime import datetime
from dotenv import load_dotenv

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag_techniques.standard_rag import StandardRAG
from rag_techniques.conversational_rag import ConversationalRAG
from rag_techniques.fusion_rag import FusionRAG
from rag_techniques.hyde_rag import HydeRAG
from rag_techniques.self_rag import SelfRAG
from rag_techniques.adaptive_rag import AdaptiveRAG
from rag_techniques.corrective_rag import CorrectiveRAG
from rag_techniques.agentic_rag import AgenticRAG
from rag_techniques.speculative_rag import SpeculativeRAG

# Import PDF processor
try:
    from pdf_processor import PDFProcessor
except ImportError:
    import importlib.util
    spec = importlib.util.spec_from_file_location("pdf_processor", 
                                                   os.path.join(os.path.dirname(__file__), "pdf_processor.py"))
    pdf_processor_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pdf_processor_module)
    PDFProcessor = pdf_processor_module.PDFProcessor

load_dotenv()


class RAGPlayground:
    """Coordinates RAG technique selection, logging, and chat history."""

    def __init__(self):
        self.techniques = {}
        self.current_logs = []
        self.conversation_history = {}
        self.rag_techniques = [
            "Standard (Naive) RAG",
            "RAG with Memory (Conversational)",
            "Fusion RAG",
            "HyDE (Hypothetical Doc Embedding)",
            "Self-RAG",
            "Adaptive RAG",
            "Corrective RAG (CRAG)",
            "Agentic RAG",
            "Speculative RAG"
        ]
    
    def _get_technique_instance(self, technique_name):
        """Get or create technique instance (allows dynamic reloading)"""
        if technique_name not in self.techniques:
            technique_map = {
                "Standard (Naive) RAG": StandardRAG,
                "RAG with Memory (Conversational)": ConversationalRAG,
                "Fusion RAG": FusionRAG,
                "HyDE (Hypothetical Doc Embedding)": HydeRAG,
                "Self-RAG": SelfRAG,
                "Adaptive RAG": AdaptiveRAG,
                "Corrective RAG (CRAG)": CorrectiveRAG,
                "Agentic RAG": AgenticRAG,
                "Speculative RAG": SpeculativeRAG,
            }
            if technique_name in technique_map:
                self.techniques[technique_name] = technique_map[technique_name]()
        return self.techniques.get(technique_name)
    
    def reload_techniques(self):
        """Reload all RAG techniques to pick up new collections"""
        self.techniques = {}

    def get_response(self, history, message, technique, dataset, session_id):
        updated_history = list(history) if history else []

        if not message.strip():
            return updated_history, list(self.current_logs)

        try:
            technique_instance = self._get_technique_instance(technique)
            
            if technique_instance:
                if hasattr(technique_instance, "process_query"):
                    if technique == "RAG with Memory (Conversational)":
                        session_history = self.conversation_history.get(session_id, [])
                        response, logs = technique_instance.process_query(
                            message, dataset, session_history
                        )
                        session_history.append({"user": message, "assistant": response})
                        self.conversation_history[session_id] = session_history
                    else:
                        response, logs = technique_instance.process_query(message, dataset)
                else:
                    response, logs = technique_instance.generate_response(message, dataset)
            else:
                response = f"🚧 {technique} coming soon..."
                logs = [
                    f"[{datetime.now().strftime('%H:%M:%S')}] INFO: {technique} not implemented yet"
                ]

            self.current_logs = logs

        except Exception as e:
            response = f"Error: {str(e)}"
            error_log = f"[{datetime.now().strftime('%H:%M:%S')}] ERROR: {str(e)}"
            self.current_logs = [error_log]
            print(f"Error in RAG processing: {e}")

        updated_history.append({"role": "user", "content": message})
        updated_history.append({"role": "assistant", "content": response})
        return updated_history, list(self.current_logs)

    def clear_conversation_history(self, session_id):
        if session_id in self.conversation_history:
            del self.conversation_history[session_id]
        return "Logs will appear here after processing..."


def get_playground() -> RAGPlayground:
    """Get RAG playground instance (no caching to allow reloading)"""
    if "rag_playground" not in st.session_state:
        st.session_state.rag_playground = RAGPlayground()
    return st.session_state.rag_playground


@st.cache_resource(show_spinner=False)
def get_pdf_processor() -> PDFProcessor:
    return PDFProcessor()


def _init_session_state():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "logs" not in st.session_state:
        st.session_state.logs = ["Logs will appear here after processing..."]
    if "available_collections" not in st.session_state:
        st.session_state.available_collections = ["tech_docs", "faq_data", "news_articles"]


def main():
    st.set_page_config(page_title="RAG Playground", layout="wide")

    rag_playground = get_playground()
    pdf_processor = get_pdf_processor()
    _init_session_state()

    def reset_conversation():
        st.session_state.chat_history = []
        st.session_state.logs = [
            rag_playground.clear_conversation_history(st.session_state.session_id)
        ]

    st.title("📚 RAG Playground with PDF Upload")
    st.caption(f"Session ID: `{st.session_state.session_id}`")

    with st.sidebar:
        st.header("⚙️ Controls")
        
        # RAG Technique Selection
        technique = st.selectbox(
            "RAG Technique",
            rag_playground.rag_techniques,
            index=0,
            help="Choose which RAG approach to use"
        )
        
        # Dataset Selection (dynamic based on uploaded PDFs)
        dataset = st.selectbox(
            "Dataset",
            st.session_state.available_collections,
            index=0,
            help="Select the document collection to query"
        )
        
        st.button("Clear Conversation", on_click=reset_conversation, use_container_width=True)
        
        st.divider()
        
        # PDF Upload Section
        st.header("📄 Upload PDF")
        
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            help="Upload a PDF to create a new searchable collection"
        )
        
        if uploaded_file is not None:
            collection_name = st.text_input(
                "Collection Name",
                value=f"pdf_{uploaded_file.name.replace('.pdf', '').replace(' ', '_')}",
                help="Name for the new collection"
            )
            
            if st.button("Process PDF", type="primary", use_container_width=True):
                with st.spinner("Processing PDF..."):
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    
                    try:
                        # Process PDF
                        num_chunks, message = pdf_processor.process_pdf(tmp_path, collection_name)
                        
                        if num_chunks > 0:
                            st.success(message)
                            # Update available collections
                            if collection_name not in st.session_state.available_collections:
                                st.session_state.available_collections.append(collection_name)
                            # Reload RAG techniques to pick up new collection
                            rag_playground.reload_techniques()
                            st.rerun()
                        else:
                            st.error(message)
                    
                    finally:
                        # Clean up temp file
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)
        
        st.divider()
        
        # Collection Management
        with st.expander("📊 Manage Collections"):
            st.caption("View and manage document collections")
            
            collections = pdf_processor.list_collections()
            
            if collections:
                for col in collections:
                    stats = pdf_processor.get_collection_stats(col)
                    st.text(f"• {col}: {stats['count']} docs")
            else:
                st.caption("No collections found")

    st.divider()

    if st.session_state.chat_history:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
    else:
        st.info("Start by asking a question about your documents.")

    prompt = st.chat_input("Ask a question about your documents...")

    if prompt:
        updated_history, logs = rag_playground.get_response(
            st.session_state.chat_history,
            prompt,
            technique,
            dataset,
            st.session_state.session_id,
        )
        st.session_state.chat_history = updated_history
        st.session_state.logs = logs if logs else ["No logs available"]
        st.rerun()

    with st.expander("Process Logs", expanded=True):
        if st.session_state.logs:
            for entry in st.session_state.logs:
                st.code(entry)
        else:
            st.caption("Logs will appear after processing.")


if __name__ == "__main__":
    main()
