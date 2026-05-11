import os
from typing import List, Dict, Any
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    DirectoryLoader
)
from langchain.schema import Document

class KnowledgeBase:
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        self.vectorstore = None
        self._initialize_vectorstore()

    def _initialize_vectorstore(self):
        """Initialize or load the vector store"""
        if os.path.exists(self.persist_directory):
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
        else:
            # Create directory if it doesn't exist
            os.makedirs(self.persist_directory, exist_ok=True)
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )

    def add_documents(self, documents: List[Document]):
        """Add documents to the knowledge base"""
        texts = self.text_splitter.split_documents(documents)
        self.vectorstore.add_documents(texts)
        self.vectorstore.persist()

    def add_texts(self, texts: List[str], metadatas: List[Dict] = None):
        """Add raw texts to the knowledge base"""
        if metadatas is None:
            metadatas = [{} for _ in texts]
        self.vectorstore.add_texts(texts, metadatas=metadatas)
        self.vectorstore.persist()

    def load_from_directory(self, directory_path: str):
        """Load documents from a directory"""
        loader = DirectoryLoader(directory_path, glob="**/*")
        documents = loader.load()
        self.add_documents(documents)

    def load_from_file(self, file_path: str):
        """Load documents from a single file"""
        if file_path.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
        else:
            loader = TextLoader(file_path)
        documents = loader.load()
        self.add_documents(documents)

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents"""
        if self.vectorstore is None:
            return []
        return self.vectorstore.similarity_search(query, k=k)

    def get_relevant_context(self, query: str, k: int = 4) -> str:
        """Get relevant context for a query"""
        docs = self.similarity_search(query, k=k)
        context = "\n\n".join([doc.page_content for doc in docs])
        return context

# Global instance
knowledge_base = KnowledgeBase()