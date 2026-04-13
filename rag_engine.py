from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai.chat_models import ChatMistralAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
import torch
import os

_vector_store = None

# We use a lightweight local model for embedding, explicitly forcing it to GPU
_embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
)

def initialize_rag(text):
    """
    Chunks the document text and stores it in a FAISS vector database.
    """
    if not text.strip():
        return False
        
    global _vector_store
    
    # Split text into manageable chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    
    chunks = text_splitter.split_text(text)
    
    # Create the vector store
    _vector_store = FAISS.from_texts(chunks, _embeddings)
    return True

def query_rag(user_query, api_key):
    """
    Queries the RAG setup using conversational Mistral.
    """
    global _vector_store
    
    if not api_key:
        return "API Key is missing. Please configure it in the sidebar."

    if _vector_store is None:
        return "Document has not been processed. Please upload and process a document first."

    try:
        # Initialize Mistral LLM
        llm = ChatMistralAI(mistral_api_key=api_key, model="mistral-large-latest")
        
        # System prompt ensuring it only answers from context
        system_prompt = (
            "You are a helpful legal assistant for the ClearPolicy platform. "
            "Use the following pieces of retrieved context to answer the user's question. "
            "If you don't know the answer or the context doesn't contain the answer, "
            "just say that you don't know and do not guess. "
            "\n\nContext:\n{context}"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])

        # Create retrieval and document chains
        retriever = _vector_store.as_retriever(search_kwargs={"k": 4})
        question_answer_chain = create_stuff_documents_chain(llm, prompt)
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)

        # Execute
        response = rag_chain.invoke({"input": user_query})
        
        return response["answer"]

    except Exception as e:
        return f"An error occurred during query: {str(e)}"
