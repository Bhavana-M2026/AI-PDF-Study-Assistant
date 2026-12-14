
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Load PDF
pdf_path = input("Enter PDF path: ")

loader = PyPDFLoader(pdf_path)
documents = loader.load()

# 2. Split PDF into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# 3. Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Store chunks in ChromaDB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="study_materials"
)

print("\nSuccessfully stored PDF in ChromaDB!")

# 5. Test semantic search
question = input("\nAsk a question about your PDF: ")

results = vectorstore.similarity_search(question, k=3)

print("\nRelevant information:")

for i, result in enumerate(results):
    print(f"\nResult {i + 1}")
    print("Page:", result.metadata["page"] + 1)
    print(result.page_content)
