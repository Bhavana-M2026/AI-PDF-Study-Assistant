# AI PDF Study Assistant

An AI-powered study assistant that helps students understand PDF documents, ask questions, generate quizzes, and prepare for examinations using Retrieval-Augmented Generation (RAG).

## Features

- **PDF Upload:** Upload educational PDF documents.
- **AI Question Answering:** Ask questions and receive answers based on uploaded PDF content.
- **RAG-Based Retrieval:** Retrieves relevant information from documents to generate context-aware answers.
- **Source Page References:** Displays the PDF pages used to generate answers.
- **Chat History:** Stores previous conversations for future reference.
- **AI Quiz Generation:** Generates multiple-choice questions based on uploaded PDFs.
- **Quiz Evaluation:** Calculates scores and provides correct answers with explanations.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Flask | Web application framework |
| Google Gemini API | AI-powered answers and quiz generation |
| LangChain | LLM integration and document processing |
| Hugging Face | Text embeddings |
| ChromaDB | Vector storage and semantic retrieval |
| PyPDF | PDF text extraction |
| SQLite | Chat history storage |
| HTML, CSS, JavaScript | Frontend development |
| Marked.js | Markdown response rendering |

## RAG Architecture

1. Upload a PDF document.
2. Extract text using PyPDF.
3. Split text into smaller chunks using LangChain.
4. Generate embeddings using Hugging Face.
5. Store embeddings in ChromaDB.
6. Retrieve relevant chunks when a student asks a question.
7. Send the retrieved context to Google Gemini.
8. Generate an answer based on the PDF content.

