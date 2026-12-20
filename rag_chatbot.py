import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load API key
load_dotenv()

# Connect to Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    # temperature=0.2,
    max_output_tokens=4096
)

# Load the embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load existing ChromaDB
vectorstore = Chroma(
    collection_name="study_materials",
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

print("\nAI PDF Study Assistant is ready!")
print("Type 'exit' to stop.\n")

while True:

    question = input("Ask your question: ")

    if question.lower() in ["exit", "quit"]:
        print("Chatbot stopped.")
        break

    # Search for relevant information in the PDF
    results = vectorstore.similarity_search(question, k=20)

    # Remove exact duplicate chunks
    context_parts = []
    seen = set()

    for doc in results:
        content = doc.page_content
        normalized = " ".join(content.split()).lower()

        if normalized not in seen:
            seen.add(normalized)
            page = doc.metadata.get("page", 0) + 1
            context_parts.append(f"[Page {page}]\n{content}")

    if not context_parts:
        print("\nI couldn't find relevant information in the uploaded PDF.\n")
        continue

    context = "\n\n".join(context_parts)

    prompt = f"""
    You are an AI PDF Study Assistant.

    Answer the question using ONLY the information
    provided in the PDF context below.

    Explain in simple English.
    Mention the PDF page number in your answer.

    If the answer is not available in the context,
    say: "I couldn't find this information in the uploaded PDF."

    PDF Context:
    {context}

    Question: {question}

    Answer:
    """

    # Generate answer using Gemini
    response = llm.invoke(prompt)
    print("\n========== GEMINI RESPONSE INFO ==========")
    print("Response length:", len(response.content))
    print("Response metadata:", response.response_metadata)
    print("==========================================")

    # Display readable response
    if isinstance(response.content, str):
        answer = response.content
    else:
        answer = "\n".join(
            item.get("text", "")
            for item in response.content
            if isinstance(item, dict) and item.get("type") == "text"
        )

    print("\nChatbot:", answer, "\n")