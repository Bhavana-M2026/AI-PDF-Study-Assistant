
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Load PDF
pdf_path = input("Enter PDF path: ")

loader = PyPDFLoader(pdf_path)
documents = loader.load()

# Split text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Convert first chunk into a vector
vector = embeddings.embed_query(chunks[0].page_content)

print("\nEmbedding generated successfully!")
print("Vector dimensions:", len(vector))
print("First 10 values:", vector[:10])
