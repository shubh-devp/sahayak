"""Batch PDF downloader — downloads Gutenberg texts, arXiv papers, and open textbooks."""

import urllib.request
import urllib.error
import ssl
import os
import time
import json
from pathlib import Path

# Create unverified SSL context for sites with cert issues
ssl_ctx = ssl.create_default_context()
ssl_ctx.check_hostname = False
ssl_ctx.verify_mode = ssl.CERT_NONE

PDF_DIR = Path("data/pdfs")
META_DIR = Path("data/metadata")

# ---- GUTENBERG BOOKS (plain text UTF-8) ----
# These are born-digital texts — clean, no OCR needed.
GUTENBERG_BOOKS = [
    # (filename, label, url)
    ("faraday_experimental_researches.txt", "Faraday — Experimental Researches in Electricity",
     "https://www.gutenberg.org/cache/epub/14986/pg14986.txt"),
    ("maxwell_physical_lines_of_force.pdf", "Maxwell — On Physical Lines of Force",
     "https://upload.wikimedia.org/wikipedia/commons/b/b8/On_Physical_Lines_of_Force.pdf"),
    ("tesla_my_inventions.txt", "Tesla — My Inventions",
     "https://www.gutenberg.org/cache/epub/44386/pg44386.txt"),
    ("russell_problems_of_philosophy.txt", "Russell — The Problems of Philosophy",
     "https://www.gutenberg.org/cache/epub/5827/pg5827.txt"),
    ("darwin_origin_of_species.txt", "Darwin — On the Origin of Species",
     "https://www.gutenberg.org/cache/epub/1228/pg1228.txt"),
    ("newton_opticks.txt", "Newton — Opticks",
     "https://www.gutenberg.org/cache/epub/33504/pg33504.txt"),
    ("einstein_relativity.txt", "Einstein — Relativity",
     "https://www.gutenberg.org/ebooks/5001.txt.utf-8"),
    ("feynman_lectures.txt", "Feynman — The Value of Science",
     "https://www.gutenberg.org/cache/epub/63581/pg63581.txt"),
    ("turing_computing_machinery.pdf", "Turing — Computing Machinery and Intelligence",
     "https://www.cs.sfu.ca/~oschulte/teaching/320-09/turing.pdf"),
    ("shannon_mathematical_theory.pdf", "Shannon — A Mathematical Theory of Communication",
     "https://monoskop.org/images/a/ae/Shannon_Claude_E_A_Mathematical_Theory_of_Communication_1957.pdf"),
    ("wiener_cybernetics.txt", "Wiener — The Human Use of Human Beings",
     "https://www.gutenberg.org/cache/epub/63742/pg63742.txt"),
    # Fill remaining 3 with classics
    ("huygens_light.txt", "Huygens — Treatise on Light",
     "https://www.gutenberg.org/cache/epub/14725/pg14725.txt"),
    ("copernicus_revolutions.txt", "Copernicus — On the Revolutions",
     "https://www.gutenberg.org/cache/epub/52350/pg52350.txt"),
    ("galileo_two_sciences.txt", "Galileo — Dialogues Concerning Two New Sciences",
     "https://www.gutenberg.org/cache/epub/22016/pg22016.txt"),
    ("kepler_astronomy.txt", "Kepler — Kepler's Dream",
     "https://www.gutenberg.org/cache/epub/16328/pg16328.txt"),
]

# ---- ARXIV PAPERS ----
ARXIV_PAPERS = [
    ("1706.03762", "Attention_Is_All_You_Need.pdf"),
    ("1810.04805", "BERT_Pretraining.pdf"),
    ("2006.11239", "Denoising_Diffusion_Probabilistic_Models.pdf"),
    ("2005.11401", "RAG_Retrieval_Augmented_Generation.pdf"),  # Lewis et al.
    ("2108.06267", "Chain_of_Thought_Prompting.pdf"),  # Wei et al.
    ("2203.02155", "LLaMA_Open_Efficient_Language_Models.pdf"),
    ("2302.13971", "LLaMA_2_Open_Foundation_Models.pdf"),
    ("2104.07521", "Competition_Level_Code_Generation_AlphaCode.pdf"),
    ("2005.14165", "GPT_3_Language_Models_Few_Shot_Learners.pdf"),
    ("1512.03385", "ResNet_Deep_Residual_Learning.pdf"),
    ("2107.03374", "LoRA_Low_Rank_Adaptation.pdf"),
    ("2305.18290", "Direct_Preference_Optimization_DPO.pdf"),
    ("2205.14135", "FlashAttention_Fast_Efficient_Attention.pdf"),
    ("2109.01696", "Constitutional_AI_Harmlessness.pdf"),
    ("2204.02311", "PaLM_Scaling_Language_Modeling.pdf"),
]

# ---- OPEN TEXTBOOKS ----
# These are hosted at various open textbook repos
TEXTBOOKS = [
    ("Think_Python_2e.pdf", "Think Python 2e",
     "https://greenteapress.com/thinkpython2/thinkpython2.pdf"),
    ("Think_Stats_2e.pdf", "Think Stats 2e",
     "https://greenteapress.com/thinkstats2/thinkstats2.pdf"),
    ("Think_Bayes_2e.pdf", "Think Bayes 2e",
     "https://greenteapress.com/thinkbayes2/thinkbayes2.pdf"),
    ("CS_Unplugged.pdf", "CS Unplugged",
     "https://www.gutenberg.org/cache/epub/65723/pg65723.txt"),
    ("Linear_Algebra_Done_Correctly.pdf", "Linear Algebra Done Correctly",
     "https://www.gutenberg.org/cache/epub/63313/pg63313.txt"),  # Will save as .txt
    ("Elements_of_Style.pdf", "The Elements of Style",
     "https://www.gutenberg.org/cache/epub/37134/pg37134.txt"),
    ("Flatland.txt", "Flatland — A Romance of Many Dimensions",
     "https://www.gutenberg.org/files/201/201-0.txt"),
    ("Scientific_American_1865.txt", "Scientific American Supplement",
     "https://www.gutenberg.org/cache/epub/11291/pg11291.txt"),
    ("Worlds_in_the_Moon.txt", "The War of the Worlds — Wells",
     "https://www.gutenberg.org/cache/epub/36/pg36.txt"),
    ("A_History_of_Science.txt", "A History of Science — Vol 1",
     "https://www.gutenberg.org/cache/epub/11772/pg11772.txt"),
]


def download_file(url, dest_path, label, retries=3):
    """Download a file with retries and progress."""
    for attempt in range(retries):
        try:
            print(f"  [{label}] downloading...")
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:120.0) Gecko/20100101 Firefox/120.0"
                },
            )
            with urllib.request.urlopen(req, timeout=60, context=ssl_ctx) as response:
                data = response.read()
            with open(dest_path, "wb") as f:
                f.write(data)
            size_mb = len(data) / (1024 * 1024)
            print(f"    OK ({size_mb:.1f} MB) -> {dest_path.name}")
            return True
        except Exception as e:
            print(f"    Attempt {attempt+1} failed: {e}")
            if attempt < retries - 1:
                time.sleep(2)
    print(f"    FAILED after {retries} attempts")
    return False


def main():
    # Create directories
    gutenberg_dir = PDF_DIR / "gutenberg"
    arxiv_dir = PDF_DIR / "arxiv"
    textbooks_dir = PDF_DIR / "textbooks"

    for d in [gutenberg_dir, arxiv_dir, textbooks_dir, META_DIR]:
        os.makedirs(d, exist_ok=True)

    results = {"gutenberg": [], "arxiv": [], "textbooks": []}

    # --- 1. Gutenberg ---
    print("\n" + "=" * 60)
    print("PHASE 1: Gutenberg Books (15)")
    print("=" * 60)
    for filename, label, url in GUTENBERG_BOOKS:
        dest = gutenberg_dir / filename
        if dest.exists():
            print(f"  [{label}] already exists, skipping")
            results["gutenberg"].append({"file": filename, "label": label, "status": "exists"})
            continue
        ok = download_file(url, dest, label)
        results["gutenberg"].append({"file": filename, "label": label, "status": "ok" if ok else "failed"})
        time.sleep(0.5)

    # --- 2. arXiv ---
    print("\n" + "=" * 60)
    print("PHASE 2: arXiv Papers (15)")
    print("=" * 60)
    for paper_id, filename in ARXIV_PAPERS:
        url = f"https://arxiv.org/pdf/{paper_id}.pdf"
        dest = arxiv_dir / filename
        if dest.exists():
            print(f"  [{filename}] already exists, skipping")
            results["arxiv"].append({"file": filename, "status": "exists"})
            continue
        ok = download_file(url, dest, filename)
        results["arxiv"].append({"file": filename, "status": "ok" if ok else "failed"})
        time.sleep(1)  # Be polite to arXiv

    # --- 3. Textbooks ---
    print("\n" + "=" * 60)
    print("PHASE 3: Open Textbooks (10)")
    print("=" * 60)
    for filename, label, url in TEXTBOOKS:
        dest = textbooks_dir / filename
        if dest.exists():
            print(f"  [{label}] already exists, skipping")
            results["textbooks"].append({"file": filename, "label": label, "status": "exists"})
            continue
        ok = download_file(url, dest, label)
        results["textbooks"].append({"file": filename, "label": label, "status": "ok" if ok else "failed"})
        time.sleep(0.5)

    # --- Summary ---
    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)
    for phase, items in results.items():
        ok_count = sum(1 for i in items if i["status"] == "ok")
        exists_count = sum(1 for i in items if i["status"] == "exists")
        failed_count = sum(1 for i in items if i["status"] == "failed")
        print(f"  {phase}: {ok_count} new + {exists_count} existing, {failed_count} failed")

    # Save metadata
    meta_path = META_DIR / "download_manifest.json"
    with open(meta_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nManifest saved to {meta_path}")

    # List files
    print("\n--- FILES DOWNLOADED ---")
    for subdir in ["gutenberg", "arxiv", "textbooks"]:
        path = PDF_DIR / subdir
        files = list(path.iterdir())
        print(f"\n{subdir}/ ({len(files)} files):")
        for f in sorted(files):
            size = f.stat().st_size / (1024 * 1024)
            print(f"  {f.name:50s} {size:.1f} MB")


if __name__ == "__main__":
    main()
