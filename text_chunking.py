
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load PDF
pdf_path = input("Enter PDF path: ")

loader = PyPDFLoader(pdf_path)
documents = loader.load()

print("Total pages:", len(documents))

# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# Divide PDF into chunks
chunks = text_splitter.split_documents(documents)

print("\nTotal chunks:", len(chunks))

# Display chunks
for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i + 1} ---")
    print("Page:", chunk.metadata["page"] + 1)
    print(chunk.page_content)
