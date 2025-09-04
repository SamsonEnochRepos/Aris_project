import os
import pickle
from typing import Dict, List, Generator, Tuple
from PyPDF2 import PdfReader

# LangChain imports for text processing and RAG
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.chains import RetrievalQA

# --- Core Changes: Using Groq and local embeddings ---
from langchain_groq import ChatGroq # Integrates Groq with LangChain
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# directories for caching vectorstores
VSTORE_DIR = "vstores"
os.makedirs(VSTORE_DIR, exist_ok=True)


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from PDF using PyPDF2."""
    text_chunks = []
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_chunks.append(page_text)
    except Exception as e:
        print(f"[extract_text_from_pdf] error: {e}")
        raise Exception(f"Failed to extract text from PDF: {str(e)}")
    
    if not text_chunks:
        raise Exception("No text could be extracted. The file might be corrupted or image-based.")
    
    return "\n\n".join(text_chunks)


def _chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Return list of text chunks using RecursiveCharacterTextSplitter."""
    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, 
            chunk_overlap=overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        return splitter.split_text(text)
    except Exception as e:
        print(f"[_chunk_text] error: {e}")
        # A simple fallback
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size - overlap)]


def _vstore_path_for(paper_id: str) -> str:
    """Gets the path for a paper's cached vector store."""
    return os.path.join(VSTORE_DIR, f"{paper_id}_vstore")


def build_or_load_vectorstore(text: str, paper_id: str):
    """
    Builds or loads a FAISS vectorstore for the paper's text.
    The embedding process still happens locally.
    """
    vpath = _vstore_path_for(paper_id)
    
    try:
        # Using a popular, efficient, and fully local embedding model
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
    except Exception as e:
        raise Exception(f"Failed to load embedding model: {str(e)}")

    if os.path.exists(vpath):
        try:
            # allow_dangerous_deserialization is needed for FAISS with pickle
            vstore = FAISS.load_local(vpath, embeddings, allow_dangerous_deserialization=True)
            print(f"[VectorStore] Loaded existing vectorstore from {vpath}")
            return vstore
        except Exception as e:
            print(f"[VectorStore] Load failed, rebuilding: {e}")

    # Build a new vectorstore if one doesn't exist
    try:
        chunks = _chunk_text(text)
        docs = [Document(page_content=c, metadata={"chunk_id": i}) for i, c in enumerate(chunks) if c.strip()]
        
        if not docs:
            raise Exception("No valid text chunks could be created from the PDF")

        vstore = FAISS.from_documents(docs, embeddings)
        vstore.save_local(vpath)
        print(f"[VectorStore] Saved new vectorstore to {vpath}")
        return vstore
        
    except Exception as e:
        raise Exception(f"Failed to build vectorstore: {str(e)}")


def _get_llm():
    """
    Initializes and returns the ChatGroq LLM client.
    It automatically uses the GROQ_API_KEY from your environment variables.
    """
    try:
        # Check if the API key is available
        if not os.getenv("GROQ_API_KEY"):
            raise ValueError("GROQ_API_KEY environment variable not set.")
            
        # Initialize the LangChain Groq chat model
        llm = ChatGroq(
            temperature=0.2,
            model_name="llama-3.3-70b-versatile", # Updated to current supported model
            max_tokens=2048,
        )
        return llm
        
    except Exception as e:
        print(f"[_get_llm] error: {e}")
        raise Exception(f"Failed to initialize Groq LLM: {str(e)}")


def generate_summaries_streaming(pdf_path: str, paper_id: str = None) -> Generator[Tuple[str, str, str], None, None]:
    """
    Generate multi-level summaries by streaming them from the Groq API.
    Yields: (level, summary, status)
    """
    try:
        text = extract_text_from_pdf(pdf_path)
        paper_id = paper_id or os.path.splitext(os.path.basename(pdf_path))[0]
        
        vstore = build_or_load_vectorstore(text, paper_id)
        retriever = vstore.as_retriever(search_kwargs={"k": 5}) # Retrieve 5 relevant chunks
        llm = _get_llm()

        qa = RetrievalQA.from_chain_type(
            llm=llm, 
            chain_type="stuff", 
            retriever=retriever
        )

        prompts = {
            "scratch": "Explain this research simply for a high school student. What is the main problem, the proposed idea, and why is it important? Keep it under 150 words.",
            "undergrad": "Summarize this research for an undergraduate. Focus on the research question, methodology, key findings, and limitations. Keep it under 200 words.",
            "masters": "Provide a detailed summary for a master's student, covering the methodology, data analysis, results, and implications for future work. Keep it under 250 words.",
            "high": "Provide a critical expert analysis. Evaluate the methodology, assess the novelty of its contributions, and compare it with existing work in the field. Keep it under 300 words."
        }

        for key, prompt in prompts.items():
            try:
                yield (key, "Generating...", "generating")
                print(f"[Groq Summarizer] Generating '{key}' summary...")
                response = qa.invoke({"query": prompt})
                summary = response.get('result', "No summary could be generated.")
                yield (key, summary.strip(), "complete")
            except Exception as e:
                error_msg = f"Error generating '{key}' summary: {str(e)}"
                print(f"[Groq Summarizer] {error_msg}")
                yield (key, error_msg, "error")
    
    except Exception as e:
        error_msg = f"A critical error occurred in the summarization process: {str(e)}"
        print(f"[Groq Summarizer] {error_msg}")
        yield ("error", error_msg, "error")


def chat_with_paper(pdf_path: str, paper_id: str = None, query: str = "") -> str:
    """
    Run a RAG QA for an arbitrary query using the paper's vectorstore and Groq API.
    """
    if not query:
        return "Please provide a question."

    try:
        text = extract_text_from_pdf(pdf_path)
        paper_id = paper_id or os.path.splitext(os.path.basename(pdf_path))[0]

        vstore = build_or_load_vectorstore(text, paper_id)
        retriever = vstore.as_retriever(search_kwargs={"k": 6}) # Use more chunks for specific questions
        llm = _get_llm()
        
        enhanced_query = f"""Based on the provided research paper content, answer the following question clearly and concisely: "{query}"
        
        Provide a direct answer based only on the information in the paper."""
        
        qa = RetrievalQA.from_chain_type(
            llm=llm, 
            chain_type="stuff", 
            retriever=retriever
        )

        response = qa.invoke({"query": enhanced_query})
        answer = response.get('result', "I couldn't generate an answer. Please try rephrasing your question.")
        return answer.strip()
        
    except Exception as e:
        error_msg = f"Chat failed: {str(e)}"
        print(f"[Groq Chat] {error_msg}")
        return error_msg

# Legacy function for compatibility, now powered by Groq
def generate_summaries(pdf_path: str, paper_id: str = None) -> Dict[str, str]:
    """
    Generates all summaries and returns them in a single dictionary.
    This is a non-streaming version for backward compatibility.
    """
    summaries = {}
    generator = generate_summaries_streaming(pdf_path, paper_id)
    for level, summary, status in generator:
        if level != "error":
            summaries[level] = summary if status == 'complete' else f"Error: {summary}"
    return summaries
