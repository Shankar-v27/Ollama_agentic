from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


pdf_path = Path(__file__).with_name("RAG.pdf")


loader = PyPDFLoader(str(pdf_path))
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=2)
chunks = splitter.split_documents(documents)

if not chunks:
    raise ValueError(
        "No text could be extracted from the document. "
        "If this is a scanned PDF, OCR is required before embedding."
    )

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.from_documents(documents=chunks, embedding=embedding_model)


query = "What are the three main stages of a RAG pipeline?"
results = db.similarity_search(query)


if results:
    print(results[0].page_content)
else:
    print("No relevant passages found.")

