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

    if vectorstore is None:
        return jsonify({
            "answer": "Please upload a PDF first."
        })

    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()

    if not question:
        return jsonify({
            "answer": "Please enter a question."
        })

    try:
        # Step 1: Retrieve relevant PDF chunks
        results = vectorstore.similarity_search(question, k=20)

        context_parts = []
        seen = set()
        pages = []

        for doc in results:
            content = doc.page_content
            normalized = " ".join(content.split()).lower()

            if normalized not in seen:
                seen.add(normalized)

                page = doc.metadata.get("page", 0) + 1
                pages.append(page)

                context_parts.append(
                    f"[Page {page}]\n{content}"
                )

        if not context_parts:
            return jsonify({
                "answer": "I couldn't find relevant information in the PDF."
            })

        context = "\n\n".join(context_parts)
        print(context)
        print("\n========== RETRIEVED PDF CONTEXT ==========")
        print(context)
        print("===========================================")

        # Step 2: Prepare Gemini prompt
        
        prompt = f"""
        You are an AI PDF Study Assistant.

        Answer the student's question using ONLY the PDF context.

        Instructions:
        1. Explain in simple English.
        2. Identify which PDF page or pages directly support your answer.
        3. Do not list pages that are not used in your answer.
        4. Do not guess page numbers.
        5. Answer using ONLY the information in the PDF context.
        6. Include all important points relevant to the question.
        7. Do not skip important details or examples.
        8. Answer every part of the student's question.
        9. Include all relevant headings and subheadings.
        10. Do not skip any important points from the PDF context.
        11. Include all relevant examples.
        12. If the question asks for all types or modes, explain every type or mode found in the context.
        13. Use simple English without changing the meaning.
        14. Do not add information that is not present in the PDF.
        15. At the end, write the source pages in exactly this format:

        Source pages: 3

        If multiple pages support the answer, write:
        Source pages: 3, 4

        If the answer is not available, say exactly:
        I couldn't find this information in the uploaded PDF.

        PDF Context:
        {context}

        Question: {question}

        Answer:
        """

        # Step 3: Generate answer
        response = llm.invoke(prompt)

        if isinstance(response.content, str):
            answer = response.content
        else:
            answer = "\n".join(
                item.get("text", "")
                for item in response.content
                if isinstance(item, dict)
                and item.get("type") == "text"
            )

        if "I couldn't find this information in the uploaded PDF." in answer:
            return jsonify({
                "answer": answer,
                "pages": []
            })

        # Save conversation in SQLite
        connection = sqlite3.connect(DATABASE)

        connection.execute(
            """
            INSERT INTO chat_history (question, answer, pages)
            VALUES (?, ?, ?)
            """,
            (question, answer, ", ".join(map(str, sorted(set(pages)))))
        )

        connection.commit()
        connection.close()

        # Extract source pages from Gemini's answer
        page_match = re.search(
            r"Source pages:\s*([\d,\s]+)",
            answer,
            re.IGNORECASE
        )

        source_pages = []

        if page_match:
            source_pages = [
                int(p.strip())
                for p in page_match.group(1).split(",")
                if p.strip().isdigit()
                and int(p.strip()) in pages
            ]

        # Remove source pages from the answer text
        answer = re.sub(
            r"\n*Source pages:\s*[\d,\s]+",
            "",
            answer,
            flags=re.IGNORECASE
        ).strip()

        return jsonify({
            "answer": answer,
            "pages": sorted(set(source_pages))
        })

    except Exception as e:
        return jsonify({
            "answer": f"Error generating answer: {str(e)}"
        })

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
