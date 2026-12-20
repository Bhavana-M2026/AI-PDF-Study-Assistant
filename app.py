import re
import json
import os
import sqlite3
from uuid import uuid4
from flask import redirect, url_for

from flask import Flask, render_template, request, jsonify, flash
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

app = Flask(__name__)
app.secret_key = "ai_pdf_study_assistant_secret"

DATABASE = "chat_history.db"


def init_db():
    connection = sqlite3.connect(DATABASE)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            pages TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()


init_db()

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Active chatbot database
vectorstore = None
pdf_chunks = []
uploaded_pdf_name = None

# Load AI models
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.2,
    max_output_tokens=5000
)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_pdf():

    global vectorstore, pdf_chunks, uploaded_pdf_name

    if "pdf" not in request.files:
        return render_template(
            "index.html",
            message="Please select a PDF."
        )

    file = request.files["pdf"]

    if file.filename == "":
        return render_template(
            "index.html",
            message="No file selected."
        )

    if not file.filename.lower().endswith(".pdf"):
        return render_template(
            "index.html",
            message="Please upload a PDF file."
        )

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    file.save(filepath)
    uploaded_pdf_name = filename

    try:
        # Step 1: Read PDF
        loader = PyPDFLoader(filepath)
        documents = loader.load()

        # Step 2: Divide text into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = splitter.split_documents(documents)
        global pdf_chunks
        pdf_chunks = chunks

        if not chunks:
            return render_template(
                "index.html",
                message="No readable text found in this PDF."
            )

        # Step 3: Store vectors in ChromaDB
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=f"pdf_{uuid4().hex}"
        )

        flash(f"PDF uploaded successfully! {len(chunks)} text chunks created.")
        return redirect(url_for("home"))

    except Exception as e:
        return render_template(
            "index.html",
            message=f"Error processing PDF: {str(e)}"
        )





@app.route("/ask", methods=["POST"])
def ask_question():

    if vectorstore is None or not pdf_chunks:
        return jsonify({
            "answer": "Please upload a PDF first.",
            "pages": []
        })

    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()

    if not question:
        return jsonify({
            "answer": "Please enter a question.",
            "pages": []
        })

    def get_response_text(response):
        content = response.content

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            parts = []

            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))

            return "\n".join(parts).strip()

        return str(content).strip()

    def get_page(doc):
        try:
            return int(doc.metadata.get("page", 0)) + 1
        except (TypeError, ValueError):
            return 1

    def normalize_token(token):
        token = token.lower()

        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"

        if len(token) > 3 and token.endswith("s"):
            return token[:-1]

        return token

    def chunk_key(doc):
        return (
            get_page(doc),
            " ".join(doc.page_content.split()).lower()
        )

    try:
        # STEP 1: Check the complete PDF size
        total_chars = sum(
            len(doc.page_content)
            for doc in pdf_chunks
        )

        print("\n========== RETRIEVAL STARTED ==========")
        print("TOTAL PDF CHUNKS:", len(pdf_chunks))
        print("TOTAL PDF CHARACTERS:", total_chars)

        # STEP 2: Select relevant PDF chunks
        # Small PDFs: examine every chunk.
        # Large PDFs: combine vector and keyword retrieval.

        MAX_CONTEXT_CHARS = 40000

        if (
            len(pdf_chunks) <= 60
            and total_chars <= MAX_CONTEXT_CHARS
        ):
            selected_docs = list(pdf_chunks)

            print("RETRIEVAL MODE: COMPLETE PDF")

        else:
            print("RETRIEVAL MODE: HYBRID SEARCH")

            selected_indices = set()

            # Build a lookup for the original PDF chunks
            chunk_lookup = {}

            for index, doc in enumerate(pdf_chunks):
                chunk_lookup.setdefault(
                    chunk_key(doc), []
                ).append(index)

            # A. Semantic search
            vector_results = vectorstore.similarity_search(
                question,
                k=min(12, len(pdf_chunks))
            )

            for doc in vector_results:
                for index in chunk_lookup.get(chunk_key(doc), []):
                    selected_indices.add(index)

            # B. Keyword search across the complete PDF
            stopwords = {
                "what", "when", "where", "which", "who",
                "why", "how", "the", "is", "are", "was",
                "were", "a", "an", "and", "or", "of",
                "in", "on", "to", "for", "with", "by",
                "from", "it", "this", "that", "these",
                "those", "explain", "define", "definition",
                "describe", "briefly", "detail", "detailed",
                "give", "write", "tell", "about", "please"
            }

            question_tokens = {
                normalize_token(token)
                for token in re.findall(
                    r"[a-zA-Z0-9]+", question.lower()
                )
                if len(token) > 2 and token not in stopwords
            }

            scored_chunks = []

            for index, doc in enumerate(pdf_chunks):

                document_tokens = {
                    normalize_token(token)
                    for token in re.findall(
                        r"[a-zA-Z0-9]+",
                        doc.page_content.lower()
                    )
                }

                score = len(
                    question_tokens.intersection(document_tokens)
                )

                if score > 0:
                    scored_chunks.append((score, index))

            scored_chunks.sort(
                key=lambda item: item[0],
                reverse=True
            )

            # Add the best keyword matches
            for score, index in scored_chunks[:15]:
                selected_indices.add(index)

            # C. Include neighbouring chunks to preserve
            # information split across chunk boundaries.
            expanded_indices = set(selected_indices)

            for index in selected_indices:
                if index > 0:
                    expanded_indices.add(index - 1)

                if index + 1 < len(pdf_chunks):
                    expanded_indices.add(index + 1)

            selected_docs = [
                pdf_chunks[index]
                for index in sorted(expanded_indices)
            ]

            # Limit context size without splitting chunks
            limited_docs = []
            current_size = 0

            for doc in selected_docs:
                size = len(doc.page_content)

                if current_size + size > MAX_CONTEXT_CHARS:
                    continue

                limited_docs.append(doc)
                current_size += size

            selected_docs = limited_docs

            if not selected_docs:
                selected_docs = vector_results

        print("SELECTED CHUNKS:", len(selected_docs))

        # STEP 3: Prepare context with page numbers
        context_parts = []
        available_pages = set()
        seen = set()

        for doc in selected_docs:

            content = doc.page_content.strip()

            if not content:
                continue

            page = get_page(doc)

            key = (page, " ".join(content.split()).lower())

            if key in seen:
                continue

            seen.add(key)
            available_pages.add(page)

            context_parts.append(
                f"[Page {page}]\n{content}"
            )

        if not context_parts:
            return jsonify({
                "answer": "I couldn't find this information in the uploaded PDF.",
                "pages": []
            })

        context = "\n\n".join(context_parts)

        print("\n========== PDF CONTEXT SENT TO GEMINI ==========")
        print(context)
        print("================================================")

        # STEP 4: Generate the answer directly
        # No intermediate filtering step.

        prompt = f"""
You are an AI PDF Study Assistant.

Your task is to answer the student's exact question
using ONLY the supplied PDF context.

1. UNDERSTAND THE QUESTION

First identify the exact subject and scope of the question.
Do not answer a different or neighbouring topic.

2. COMPLETENESS

For questions asking for types, modes, categories,
classifications, components, characteristics, features,
advantages, disadvantages, stages, phases or layers:

- Examine all supplied PDF passages.
- Identify every relevant item in the requested topic.
- Include every item found in the PDF.
- Do not stop after the first two or three items.
- Include the available explanation and examples for each item.
- Preserve all relevant rows when information comes from a table.
- Do not mix different classification systems.

For explanation questions, include all important information
that directly explains the requested subject.

3. ANSWER LENGTH

- "Define": Give the definition and essential clarification.
- "Briefly explain": Give a concise explanation.
- "Explain": Give a proper explanation with relevant points.
- "Explain in detail": Give a comprehensive explanation
  using the relevant information in the PDF.

Do not give only a definition when a detailed explanation
is requested.

4. TOPIC RELEVANCE

- Include only information needed to answer the question.
- Do not explain unrelated topics.
- Do not add neighbouring concepts unnecessarily.
- Do not use outside knowledge.
- Do not invent examples or facts.

5. PDF ACCURACY

- Follow the terminology used in the PDF.
- Preserve the meaning of the original content.
- Do not omit relevant information.
- Use simple English.
- Organize the answer with headings and bullet points
  when appropriate.

6. SOURCE REFERENCES

Use the original page numbers provided in the context.
At the end, write:

Source pages: 3, 4

Mention only pages that support your answer.

If the requested information is not available, respond exactly:

I couldn't find this information in the uploaded PDF.

PDF CONTEXT:

{context}

STUDENT QUESTION:

{question}

Write the complete, focused answer:
"""

        # STEP 5: Call Gemini
        response = llm.invoke(prompt)

        answer = get_response_text(response)

        if not answer:
            return jsonify({
                "answer": "I couldn't generate an answer. Please try again.",
                "pages": []
            })

        if "I couldn't find this information in the uploaded PDF." in answer:
            return jsonify({
                "answer": answer,
                "pages": []
            })

        # STEP 6: Extract source pages
        page_match = re.search(
            r"Source pages:\s*([\d,\s]+)",
            answer,
            re.IGNORECASE
        )

        source_pages = []

        if page_match:
            source_pages = sorted(set(
                int(p.strip())
                for p in page_match.group(1).split(",")
                if p.strip().isdigit()
                and int(p.strip()) in available_pages
            ))

        # Remove source reference from answer text
        answer = re.sub(
            r"\n*Source pages:\s*[\d,\s]+",
            "",
            answer,
            flags=re.IGNORECASE
        ).strip()

        # STEP 7: Save chat history
        with sqlite3.connect(DATABASE) as connection:
            connection.execute(
                """
                INSERT INTO chat_history (question, answer, pages)
                VALUES (?, ?, ?)
                """,
                (
                    question,
                    answer,
                    ", ".join(map(str, source_pages))
                )
            )

        print("ANSWER GENERATED SUCCESSFULLY")
        print("SOURCE PAGES:", source_pages)

        return jsonify({
            "answer": answer,
            "pages": source_pages
        })

    except Exception as e:

        print("ERROR IN ASK QUESTION:", str(e))

        return jsonify({
            "answer": f"Error generating answer: {str(e)}",
            "pages": []
        }), 500

@app.route("/history")
def chat_history():

    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row

    history = connection.execute(
        """
        SELECT * FROM chat_history
        ORDER BY created_at DESC
        """
    ).fetchall()

    connection.close()

    return render_template(
        "history.html",
        history=history
    )

@app.route("/quiz")
def quiz():

    if vectorstore is None:
        return render_template(
            "quiz.html",
            message="Please upload a PDF before starting a quiz.",
            pdf_name=None
        )

    return render_template(
        "quiz.html",
        message="Your PDF is ready! Generate your quiz.",
        pdf_name=uploaded_pdf_name
    )


@app.route("/generate-quiz", methods=["POST"])
def generate_quiz():

    if not pdf_chunks:
        return jsonify({
            "error": "Please upload a PDF first."
        }), 400

    pdf_text = "\n\n".join(
        chunk.page_content for chunk in pdf_chunks
    )

    pdf_text = pdf_text[:25000]

    prompt = f"""
    You are an AI quiz generator.

    Create exactly 10 multiple-choice questions
    using ONLY the information in the PDF below.

    Each question must have four options: A, B, C, and D.

    Return only valid JSON in this format:

    {{
        "questions": [
            {{
                "question": "Question text",
                "options": {{
                    "A": "Option 1",
                    "B": "Option 2",
                    "C": "Option 3",
                    "D": "Option 4"
                }},
                "correct_answer": "A",
                "explanation": "Simple explanation"
            }}
        ]
    }}

    PDF CONTENT:
    {pdf_text}
    """

    try:

        response = llm.invoke(prompt)
        result = response.content

        # Step 1: Convert response into a string
        if isinstance(result, list):

            text_parts = []

            for item in result:

                if isinstance(item, str):
                    text_parts.append(item)

                elif isinstance(item, dict) and "text" in item:
                    text_parts.append(item["text"])

            result = "\n".join(text_parts)

        # Step 2: Check response type
        if not isinstance(result, str):
            raise ValueError("Invalid Gemini response.")

        # Step 3: Remove Markdown formatting
        result = result.strip()

        result = re.sub(
            r"^```json\s*", "", result,
            flags=re.IGNORECASE
        )

        result = re.sub(r"^```\s*", "", result)
        result = re.sub(r"\s*```$", "", result)

        # Step 4: Extract JSON
        start = result.find("{")
        end = result.rfind("}")

        if start == -1 or end == -1:
            raise ValueError("Gemini did not return valid JSON.")

        result = result[start:end + 1]

        # Step 5: Validate JSON
        quiz_data = json.loads(result)

        return jsonify({
            "result": json.dumps(quiz_data)
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500



if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
