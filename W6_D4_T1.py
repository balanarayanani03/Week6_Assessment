
import os
import fitz  # PyMuPDF
from docx import Document
import logging

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


def extract_text(path):

    ext = os.path.splitext(path)[1].lower()

    try:

        # PDF extraction
        if ext == ".pdf":

            pages = []

            pdf = fitz.open(path)

            if pdf.is_encrypted:
                if not pdf.authenticate(""):
                    logging.warning(
                        f"Password protected PDF skipped: {path}"
                    )
                    return []

            for page in pdf:
                text = page.get_text()

                if text.strip():
                    pages.append(text)

            pdf.close()

            if not pages:
                logging.warning(
                    f"No extractable text (possibly scanned PDF): {path}"
                )

            return pages

        # Word extraction
        elif ext == ".docx":

            doc = Document(path)

            sections = []

            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    sections.append(paragraph.text)

            return sections

        # TXT extraction
        elif ext == ".txt":

            with open(path, "r", encoding="utf-8-sig") as file:
                text = file.read()

            return [text] if text.strip() else []

        else:
            logging.warning(f"Unsupported file: {path}")
            return []

    except UnicodeDecodeError:
        logging.warning(f"Encoding error: {path}")
        return []

    except Exception as e:
        logging.error(f"Error reading {path}: {e}")
        return []


# Extract all documents
def main():

    folder = "data"

    total_files = 0
    total_pages = 0
    total_characters = 0

    print("\nEXTRACTION SUMMARY")
    print("-" * 70)

    for filename in os.listdir(folder):

        path = os.path.join(folder, filename)

        if not os.path.isfile(path):
            continue

        ext = os.path.splitext(filename)[1].lower()

        if ext not in [".pdf", ".docx", ".txt"]:
            continue

        content = extract_text(path)

        if not content:
            if os.path.getsize(path) == 0:
                logging.warning(f"Empty file: {filename}")

        characters = sum(len(text) for text in content)

        total_files += 1
        total_pages += len(content)
        total_characters += characters

        print(
            f"{filename} | {ext} | "
            f"{len(content)} | {characters}"
        )

    print("-" * 70)
    print("Total files:", total_files)
    print("Total pages/sections:", total_pages)
    print("Total characters:", total_characters)


if __name__ == "__main__":
    main()
