"""
PDF Processing Module for RAG Playground
Handles PDF upload, text extraction, chunking, and ChromaDB ingestion
"""
import os
import uuid
import chromadb
from typing import List, Dict, Tuple
from pyprojroot import here
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from load_config import APPConfig
from datetime import datetime

APP_CONFIG = APPConfig.load()


class PDFProcessor:
    """Process PDF files and add them to ChromaDB collections"""
    
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(model=APP_CONFIG.embedding_model)
        self.chroma_client = chromadb.PersistentClient(
            path=str(here(APP_CONFIG.chroma_db_path))
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
        
    def extract_text_from_pdf(self, pdf_path: str) -> Tuple[List[str], List[Dict]]:
        """
        Extract text from PDF and split into chunks
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Tuple of (chunks, metadata_list)
        """
        try:
            # Load PDF
            loader = PyPDFLoader(pdf_path)
            pages = loader.load()
            
            # Split into chunks
            chunks = self.text_splitter.split_documents(pages)
            
            # Prepare chunks and metadata
            chunk_texts = []
            metadata_list = []
            
            filename = os.path.basename(pdf_path)
            
            for i, chunk in enumerate(chunks):
                chunk_texts.append(chunk.page_content)
                metadata_list.append({
                    "source": filename,
                    "chunk_id": i,
                    "page": chunk.metadata.get("page", 0),
                    "upload_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "type": "pdf_upload"
                })
            
            return chunk_texts, metadata_list
            
        except Exception as e:
            raise Exception(f"Error extracting text from PDF: {str(e)}")
    
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Create embeddings for text chunks
        
        Args:
            texts: List of text chunks
            
        Returns:
            List of embeddings
        """
        try:
            embeddings = self.embeddings.embed_documents(texts)
            return embeddings
        except Exception as e:
            raise Exception(f"Error creating embeddings: {str(e)}")
    
    def add_to_collection(
        self, 
        collection_name: str, 
        texts: List[str], 
        embeddings: List[List[float]], 
        metadata_list: List[Dict]
    ) -> int:
        """
        Add documents to ChromaDB collection
        
        Args:
            collection_name: Name of collection
            texts: List of text chunks
            embeddings: List of embeddings
            metadata_list: List of metadata dicts
            
        Returns:
            Number of documents added
        """
        try:
            # Get or create collection
            try:
                collection = self.chroma_client.get_collection(collection_name)
            except:
                collection = self.chroma_client.create_collection(collection_name)
            
            # Generate unique IDs
            ids = [f"pdf_{uuid.uuid4().hex[:8]}_{i}" for i in range(len(texts))]
            
            # Add to collection
            collection.add(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadata_list
            )
            
            return len(texts)
            
        except Exception as e:
            raise Exception(f"Error adding to collection: {str(e)}")
    
    def process_pdf(
        self, 
        pdf_path: str, 
        collection_name: str = "pdf_uploads"
    ) -> Tuple[int, str]:
        """
        Complete PDF processing pipeline
        
        Args:
            pdf_path: Path to PDF file
            collection_name: Target collection name
            
        Returns:
            Tuple of (number of chunks added, status message)
        """
        try:
            # Extract text
            chunks, metadata_list = self.extract_text_from_pdf(pdf_path)
            
            if not chunks:
                return 0, "No text extracted from PDF"
            
            # Create embeddings
            embeddings = self.create_embeddings(chunks)
            
            # Add to ChromaDB
            num_added = self.add_to_collection(
                collection_name, 
                chunks, 
                embeddings, 
                metadata_list
            )
            
            filename = os.path.basename(pdf_path)
            message = f"✅ Successfully processed '{filename}': {num_added} chunks added to '{collection_name}'"
            
            return num_added, message
            
        except Exception as e:
            return 0, f"❌ Error processing PDF: {str(e)}"
    
    def list_collections(self) -> List[str]:
        """List all available collections"""
        try:
            collections = self.chroma_client.list_collections()
            return [col.name for col in collections]
        except Exception as e:
            return []
    
    def get_collection_stats(self, collection_name: str) -> Dict:
        """Get statistics for a collection"""
        try:
            collection = self.chroma_client.get_collection(collection_name)
            count = collection.count()
            
            # Get sample metadata
            results = collection.get(limit=1, include=['metadatas'])
            sample_metadata = results['metadatas'][0] if results['metadatas'] else {}
            
            return {
                "name": collection_name,
                "count": count,
                "sample_metadata": sample_metadata
            }
        except Exception as e:
            return {
                "name": collection_name,
                "count": 0,
                "error": str(e)
            }
    
    def delete_collection(self, collection_name: str) -> str:
        """Delete a collection"""
        try:
            self.chroma_client.delete_collection(collection_name)
            return f"✅ Deleted collection '{collection_name}'"
        except Exception as e:
            return f"❌ Error deleting collection: {str(e)}"


if __name__ == "__main__":
    # Example usage
    processor = PDFProcessor()
    
    # List existing collections
    print("Existing collections:")
    for col in processor.list_collections():
        stats = processor.get_collection_stats(col)
        print(f"  - {col}: {stats['count']} documents")
