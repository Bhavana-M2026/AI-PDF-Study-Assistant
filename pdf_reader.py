
from langchain_community.document_loaders import PyPDFLoader

def extract_pdf_text(file_path):

    # Load the PDF
    loader = PyPDFLoader(file_path)

    # Extract text page by page
    pages = loader.load()

    print("\nPDF successfully loaded!")
    print("Total pages:", len(pages))

    for page in pages:
        page_number = page.metadata["page"] + 1

        print(f"\n--- Page {page_number} ---")
        print(page.page_content[:1000])

    return pages


if __name__ == "__main__":

    pdf_path = input("Enter your PDF file path: ")

    try:
        documents = extract_pdf_text(pdf_path)
        print("\nPDF text extraction completed!")

    except Exception as e:
        print("\nError:", e)
