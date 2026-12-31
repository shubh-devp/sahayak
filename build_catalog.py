"""Catalog search — searches book metadata by title and author."""

import csv
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "catalog.csv"

CATALOG = [
    # ── Gutenberg (A01–A15) ──
    ("Experimental Researches in Electricity, Vol. 1", "Michael Faraday", 1839, "A01", 2, "faraday_experimental_researches.txt"),
    ("On the Origin of Species", "Charles Darwin", 1859, "A02", 3, "darwin_origin_of_species.txt"),
    ("Relativity: The Special and General Theory", "Albert Einstein", 1916, "A03", 2, "einstein_relativity.txt"),
    ("Opticks", "Isaac Newton", 1704, "A04", 2, "newton_opticks.txt"),
    ("On the Revolutions of the Celestial Spheres", "Nicolaus Copernicus", 1543, "A05", 1, "copernicus_revolutions.txt"),
    ("Dialogues Concerning Two New Sciences", "Galileo Galilei", 1638, "A06", 1, "galileo_two_sciences.txt"),
    ("Treatise on Light", "Christiaan Huygens", 1690, "A07", 1, "huygens_light.txt"),
    ("The Problems of Philosophy", "Bertrand Russell", 1912, "A08", 2, "russell_problems_of_philosophy.txt"),
    ("New Astronomy", "Johannes Kepler", 1609, "A09", 1, "kepler_astronomy.txt"),
    ("My Inventions", "Nikola Tesla", 1919, "A10", 2, "tesla_my_inventions.txt"),
    ("Cybernetics", "Norbert Wiener", 1948, "A11", 2, "wiener_cybernetics.txt"),
    ("A Mathematical Theory of Communication", "Claude Shannon", 1948, "A12", 2, "shannon_mathematical_theory.pdf"),
    ("Computing Machinery and Intelligence", "Alan Turing", 1950, "A13", 2, "turing_computing_machinery.pdf"),
    ("On Physical Lines of Force", "James Clerk Maxwell", 1861, "A14", 1, "maxwell_physical_lines_of_force.pdf"),
    ("Six Easy Pieces", "Richard Feynman", 1963, "A15", 3, "feynman_lectures.txt"),
    # ── arXiv (B01–B15) ──
    ("Attention Is All You Need", "Ashish Vaswani et al.", 2017, "B01", 3, "Attention_Is_All_You_Need.pdf"),
    ("BERT: Pre-training of Deep Bidirectional Transformers", "Jacob Devlin et al.", 2018, "B02", 3, "BERT_Pretraining.pdf"),
    ("Language Models are Few-Shot Learners (GPT-3)", "Tom B. Brown et al.", 2020, "B03", 3, "GPT_3_Language_Models_Few_Shot_Learners.pdf"),
    ("LLaMA: Open and Efficient Foundation Language Models", "Hugo Touvron et al.", 2023, "B04", 2, "LLaMA_Open_Efficient_Language_Models.pdf"),
    ("LLaMA 2: Open Foundation Models", "Hugo Touvron et al.", 2023, "B05", 2, "LLaMA_2_Open_Foundation_Models.pdf"),
    ("Retrieval-Augmented Generation (RAG)", "Patrick Lewis et al.", 2020, "B06", 2, "RAG_Retrieval_Augmented_Generation.pdf"),
    ("Direct Preference Optimization (DPO)", "Rafael Rafailov et al.", 2023, "B07", 2, "Direct_Preference_Optimization_DPO.pdf"),
    ("LoRA: Low-Rank Adaptation of Large Language Models", "Edward Hu et al.", 2021, "B08", 2, "LoRA_Low_Rank_Adaptation.pdf"),
    ("Deep Residual Learning for Image Recognition (ResNet)", "Kaiming He et al.", 2015, "B09", 3, "ResNet_Deep_Residual_Learning.pdf"),
    ("Denoising Diffusion Probabilistic Models (DDPM)", "Jonathan Ho et al.", 2020, "B10", 2, "Denoising_Diffusion_Probabilistic_Models.pdf"),
    ("PaLM: Scaling Language Modeling with Pathways", "Aakanksha Chowdhery et al.", 2022, "B11", 2, "PaLM_Scaling_Language_Modeling.pdf"),
    ("FlashAttention: Fast and Memory-Efficient Exact Attention", "Tri Dao et al.", 2022, "B12", 2, "FlashAttention_Fast_Efficient_Attention.pdf"),
    ("Chain-of-Thought Prompting Elicits Reasoning", "Jason Wei et al.", 2022, "B13", 2, "Chain_of_Thought_Prompting.pdf"),
    ("Constitutional AI: Harmlessness from AI Feedback", "Yuntao Bai et al.", 2022, "B14", 2, "Constitutional_AI_Harmlessness.pdf"),
    ("Competition-Level Code Generation (AlphaCode)", "Yujia Li et al.", 2022, "B15", 1, "Competition_Level_Code_Generation_AlphaCode.pdf"),
    # ── Textbooks (C01–C06 — only readable files) ──
    ("Think Python: How to Think Like a Computer Scientist", "Allen B. Downey", 2015, "C01", 3, "Think_Python_2e.pdf"),
    ("Think Stats: Exploratory Data Analysis in Python", "Allen B. Downey", 2014, "C02", 2, "Think_Stats_2e.pdf"),
    ("Think Bayes: Bayesian Statistics in Python", "Allen B. Downey", 2013, "C03", 2, "Think_Bayes_2e.pdf"),
    ("Flatland: A Romance of Many Dimensions", "Edwin A. Abbott", 1884, "C04", 2, "Flatland.txt"),
    ("The War of the Worlds", "H. G. Wells", 1898, "C05", 1, "Worlds_in_the_Moon.txt"),
    ("Scientific American, Volume 12, 1865", "Various", 1865, "C06", 1, "Scientific_American_1865.txt"),
]


def build_csv():
    """Create catalog.csv with header and all rows."""
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["title", "author", "year", "shelf_location", "copies", "pdf_filename"])
        for row in CATALOG:
            writer.writerow(row)
    print(f"catalog.csv written with {len(CATALOG)} rows at {CSV_PATH}")


STOP_WORDS = {"the", "a", "an", "is", "are", "was", "were", "be", "been",
               "has", "have", "had", "do", "does", "did", "will", "would",
               "can", "could", "shall", "should", "may", "might", "must",
               "of", "in", "on", "at", "by", "for", "with", "to", "from",
               "and", "or", "but", "not", "no", "any", "all", "some",
               "book", "books", "about", "there", "our", "we", "it", "its",
               "you", "your", "they", "them", "their", "me", "my", "i"}


def search_catalog(query):
    """
    Search title and author columns using whole-word matching.

    Strips stop words, then checks each query word as a whole-word match
    against title/author.  Returns up to 3 formatted result strings.
    """
    scored = []
    q = query.lower()
    words = [w.strip("?:!.,;\"'()[]-") for w in q.split()
             if len(w) > 1 and w.lower() not in STOP_WORDS]
    if not words:
        words = [w.strip("?:!.,;\"'()[]-") for w in q.split() if len(w) > 1]

    for title, author, year, shelf, copies, fname in CATALOG:
        t_words = set(title.lower().split())
        a_words = set(author.lower().split())
        all_words = t_words | a_words

        # Count whole-word matches (not substrings)
        word_matches = sum(1 for w in words if w in all_words)

        # Bonus for exact query-as-substring in title/author
        if q in title.lower() or q in author.lower():
            word_matches += 5

        if word_matches:
            scored.append((word_matches, title, author, year, shelf, copies))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = []
    for _, title, author, year, shelf, copies in scored[:3]:
        results.append(
            f"Yes, {title} by {author} ({year}). "
            f"Shelf: {shelf}. {copies} copies available."
        )

    if not results:
        return "No book found matching your query. Try searching for a different title or author."

    return "\n".join(results)


if __name__ == "__main__":
    build_csv()
    print("\nSearch test — 'faraday':")
    print(search_catalog("faraday"))
    print("\nSearch test — 'einstein':")
    print(search_catalog("einstein"))
    print("\nSearch test — 'attention':")
    print(search_catalog("attention"))
    print("\nSearch test — 'quantum':")
    print(search_catalog("quantum"))