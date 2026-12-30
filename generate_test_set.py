"""Generate synthetic test questions from representative PDFs/texts via Gemini API."""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "data" / "pdfs"
OUT_DIR = BASE_DIR / "data" / "test_set"
EXCERPT_PAGES = 3

CHUNK_SIZE = 3000

REPRESENTATIVE_FILES = [
    ("gutenberg", "darwin_origin_of_species.txt"),
    ("arxiv", "Attention_Is_All_You_Need.pdf"),
    ("arxiv", "Denoising_Diffusion_Probabilistic_Models.pdf"),
    ("textbooks", "Think_Python_2e.pdf"),
    ("textbooks", "A_History_of_Science.txt"),
]


def extract_text(file_path: Path) -> str:
    ext = file_path.suffix.lower()
    if ext == ".txt":
        try:
            return file_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return file_path.read_text(encoding="latin-1", errors="replace")

    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(str(file_path))
        text = []
        for i, page in enumerate(reader.pages):
            if i >= EXCERPT_PAGES:
                break
            t = page.extract_text()
            if t:
                text.append(t)
        return "\n".join(text)
    except Exception:
        return ""


def call_gemini(prompt: str) -> str:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "temperature": 0.4,
            "max_output_tokens": 4096,
        },
    )
    return response.text.strip()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_questions = []
    qid = 1

    for subdir, filename in REPRESENTATIVE_FILES:
        file_path = PDF_DIR / subdir / filename
        if not file_path.exists():
            print(f"  SKIP {subdir}/{filename} — not found")
            continue

        print(f"  Reading {subdir}/{filename} ...", end=" ")
        text = extract_text(file_path)
        if not text:
            print("NO TEXT")
            continue

        if len(text) > CHUNK_SIZE * 3:
            text = text[:CHUNK_SIZE * 3]
        print(f"{len(text)} chars")

        prompt = (
            "Read this document excerpt. Generate exactly 10 questions "
            "a student studying this topic might ask. Each question must be "
            "answerable from the text provided. For each question, provide: "
            "the question, the exact answer from the text, and the paragraph "
            "number where the answer is found. Make questions varied: "
            "some specific (What is X?), some conceptual (Explain Y), "
            "some comparative (Compare A and B). "
            "Output as a JSON array where each object has keys: "
            "question, answer, paragraph.\n\n"
            f"DOCUMENT EXCERPT ({filename}):\n{text[:CHUNK_SIZE]}"
        )

        print(f"  Asking Gemini ...", end=" ")
        try:
            response = call_gemini(prompt)
        except Exception as e:
            print(f"FAILED: {e}")
            continue

        json_start = response.find("[")
        json_end = response.rfind("]") + 1
        if json_start == -1 or json_end <= json_start:
            print("NO JSON in response")
            continue

        raw = response[json_start:json_end]
        try:
            items = json.loads(raw)
        except json.JSONDecodeError:
            print("BAD JSON")
            continue

        if not isinstance(items, list):
            items = [items]

        for item in items:
            if isinstance(item, dict) and "question" in item:
                all_questions.append(
                    {
                        "id": qid,
                        "question": item["question"],
                        "answer": item.get("answer", ""),
                        "source_pdf": f"{subdir}/{filename}",
                        "source_paragraph": item.get("paragraph", 0),
                    }
                )
                qid += 1

        print(f"{len(items)} questions")

    output_path = OUT_DIR / "synthetic_questions.json"
    output_path.write_text(json.dumps(all_questions, indent=2), encoding="utf-8")
    print(f"\nGenerated {len(all_questions)} questions from {len(REPRESENTATIVE_FILES)} PDFs")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()