"""PostgreSQL database setup and book catalog operations."""

import os
import psycopg2
from psycopg2 import sql
from dotenv import load_dotenv

load_dotenv()

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "sahayak")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASS = os.getenv("DB_PASS", "")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(BASE_DIR, "data", "pdfs")


def get_connection(dbname=None):
    """Return a connection to the given database (or the default one)."""
    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=dbname or DB_NAME,
        user=DB_USER,
        password=DB_PASS,
    )
    conn.autocommit = True
    return conn


def create_database():
    """Create the sahayak database if it does not exist."""
    conn = get_connection(dbname="postgres")
    cur = conn.cursor()
    cur.execute(
        "SELECT 1 FROM pg_database WHERE datname = %s", (DB_NAME,)
    )
    if not cur.fetchone():
        cur.execute(
            sql.SQL("CREATE DATABASE {}").format(sql.Identifier(DB_NAME))
        )
        print(f"Database '{DB_NAME}' created.")
    else:
        print(f"Database '{DB_NAME}' already exists.")
    cur.close()
    conn.close()


def create_table():
    """Create the books table if it does not exist."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS books (
            id SERIAL PRIMARY KEY,
            title TEXT NOT NULL,
            author TEXT NOT NULL,
            year INTEGER,
            shelf_location TEXT,
            copies INTEGER DEFAULT 1,
            pdf_filename TEXT,
            file_path TEXT
        );
    """)
    print("Table 'books' ready.")
    cur.close()
    conn.close()



def insert_book(title, author, year, shelf_location, copies=1,
                pdf_filename=None, file_path=None):
    """Insert one row into the books table."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO books (title, author, year, shelf_location, copies,
                           pdf_filename, file_path)
        VALUES (%s, %s, %s, %s, %s, %s, %s);
    """, (title, author, year, shelf_location, copies,
          pdf_filename, file_path))
    cur.close()
    conn.close()


def search_books(query):
    """Return rows where title or author matches the query (case-insensitive)."""
    conn = get_connection()
    cur = conn.cursor()
    like_pattern = f"%{query}%"
    cur.execute("""
        SELECT id, title, author, year, shelf_location, copies,
               pdf_filename
        FROM books
        WHERE title ILIKE %s OR author ILIKE %s
        ORDER BY id;
    """, (like_pattern, like_pattern))
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows



def seed_books():
    """Populate the books table for every PDF / text we downloaded."""

    # Each entry: (title, author, year, shelf_location, copies,
    #              pdf_filename, file_path)
    gutenberg_shelf = iter([f"A{str(i).zfill(2)}" for i in range(1, 16)])
    arxiv_shelf = iter([f"B{str(i).zfill(2)}" for i in range(1, 16)])
    textbook_shelf = iter([f"C{str(i).zfill(2)}" for i in range(1, 11)])

    records = [

        # --- Gutenberg (15) shelf A01–A15 ---
        (
            "Experimental Researches in Electricity",
            "Michael Faraday",
            1855,
            next(gutenberg_shelf),
            1,
            "faraday_experimental_researches.txt",
            "data/pdfs/gutenberg/faraday_experimental_researches.txt",
        ),
        (
            "On Physical Lines of Force",
            "James Clerk Maxwell",
            1861,
            next(gutenberg_shelf),
            1,
            "maxwell_physical_lines_of_force.pdf",
            "data/pdfs/gutenberg/maxwell_physical_lines_of_force.pdf",
        ),
        (
            "My Inventions",
            "Nikola Tesla",
            1919,
            next(gutenberg_shelf),
            1,
            "tesla_my_inventions.txt",
            "data/pdfs/gutenberg/tesla_my_inventions.txt",
        ),
        (
            "The Problems of Philosophy",
            "Bertrand Russell",
            1912,
            next(gutenberg_shelf),
            1,
            "russell_problems_of_philosophy.txt",
            "data/pdfs/gutenberg/russell_problems_of_philosophy.txt",
        ),
        (
            "On the Origin of Species",
            "Charles Darwin",
            1859,
            next(gutenberg_shelf),
            1,
            "darwin_origin_of_species.txt",
            "data/pdfs/gutenberg/darwin_origin_of_species.txt",
        ),
        (
            "Opticks",
            "Isaac Newton",
            1704,
            next(gutenberg_shelf),
            1,
            "newton_opticks.txt",
            "data/pdfs/gutenberg/newton_opticks.txt",
        ),
        (
            "Relativity: The Special and General Theory",
            "Albert Einstein",
            1916,
            next(gutenberg_shelf),
            1,
            "einstein_relativity.txt",
            "data/pdfs/gutenberg/einstein_relativity.txt",
        ),
        (
            "The Value of Science",
            "Richard Feynman",
            1955,
            next(gutenberg_shelf),
            1,
            "feynman_lectures.txt",
            "data/pdfs/gutenberg/feynman_lectures.txt",
        ),
        (
            "Computing Machinery and Intelligence",
            "Alan Turing",
            1950,
            next(gutenberg_shelf),
            1,
            "turing_computing_machinery.pdf",
            "data/pdfs/gutenberg/turing_computing_machinery.pdf",
        ),
        (
            "A Mathematical Theory of Communication",
            "Claude Shannon",
            1948,
            next(gutenberg_shelf),
            1,
            "shannon_mathematical_theory.pdf",
            "data/pdfs/gutenberg/shannon_mathematical_theory.pdf",
        ),
        (
            "The Human Use of Human Beings",
            "Norbert Wiener",
            1950,
            next(gutenberg_shelf),
            1,
            "wiener_cybernetics.txt",
            "data/pdfs/gutenberg/wiener_cybernetics.txt",
        ),
        (
            "Treatise on Light",
            "Christiaan Huygens",
            1690,
            next(gutenberg_shelf),
            1,
            "huygens_light.txt",
            "data/pdfs/gutenberg/huygens_light.txt",
        ),
        (
            "On the Revolutions of the Heavenly Spheres",
            "Nicolaus Copernicus",
            1543,
            next(gutenberg_shelf),
            1,
            "copernicus_revolutions.txt",
            "data/pdfs/gutenberg/copernicus_revolutions.txt",
        ),
        (
            "Dialogues Concerning Two New Sciences",
            "Galileo Galilei",
            1638,
            next(gutenberg_shelf),
            1,
            "galileo_two_sciences.txt",
            "data/pdfs/gutenberg/galileo_two_sciences.txt",
        ),
        (
            "Kepler's Dream",
            "Johannes Kepler",
            1634,
            next(gutenberg_shelf),
            1,
            "kepler_astronomy.txt",
            "data/pdfs/gutenberg/kepler_astronomy.txt",
        ),

        # --- arXiv (15) shelf B01–B15 ---
        (
            "Attention Is All You Need",
            "Vaswani et al.",
            2017,
            next(arxiv_shelf),
            1,
            "Attention_Is_All_You_Need.pdf",
            "data/pdfs/arxiv/Attention_Is_All_You_Need.pdf",
        ),
        (
            "BERT: Pre-training of Deep Bidirectional Transformers",
            "Devlin et al.",
            2018,
            next(arxiv_shelf),
            1,
            "BERT_Pretraining.pdf",
            "data/pdfs/arxiv/BERT_Pretraining.pdf",
        ),
        (
            "Denoising Diffusion Probabilistic Models",
            "Ho et al.",
            2020,
            next(arxiv_shelf),
            1,
            "Denoising_Diffusion_Probabilistic_Models.pdf",
            "data/pdfs/arxiv/Denoising_Diffusion_Probabilistic_Models.pdf",
        ),
        (
            "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            "Lewis et al.",
            2020,
            next(arxiv_shelf),
            1,
            "RAG_Retrieval_Augmented_Generation.pdf",
            "data/pdfs/arxiv/RAG_Retrieval_Augmented_Generation.pdf",
        ),
        (
            "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
            "Wei et al.",
            2022,
            next(arxiv_shelf),
            1,
            "Chain_of_Thought_Prompting.pdf",
            "data/pdfs/arxiv/Chain_of_Thought_Prompting.pdf",
        ),
        (
            "LLaMA: Open and Efficient Foundation Language Models",
            "Touvron et al.",
            2023,
            next(arxiv_shelf),
            1,
            "LLaMA_Open_Efficient_Language_Models.pdf",
            "data/pdfs/arxiv/LLaMA_Open_Efficient_Language_Models.pdf",
        ),
        (
            "LLaMA 2: Open Foundation and Fine-Tuned Chat Models",
            "Touvron et al.",
            2023,
            next(arxiv_shelf),
            1,
            "LLaMA_2_Open_Foundation_Models.pdf",
            "data/pdfs/arxiv/LLaMA_2_Open_Foundation_Models.pdf",
        ),
        (
            "Competition-Level Code Generation with AlphaCode",
            "Li et al.",
            2022,
            next(arxiv_shelf),
            1,
            "Competition_Level_Code_Generation_AlphaCode.pdf",
            "data/pdfs/arxiv/Competition_Level_Code_Generation_AlphaCode.pdf",
        ),
        (
            "Language Models are Few-Shot Learners (GPT-3)",
            "Brown et al.",
            2020,
            next(arxiv_shelf),
            1,
            "GPT_3_Language_Models_Few_Shot_Learners.pdf",
            "data/pdfs/arxiv/GPT_3_Language_Models_Few_Shot_Learners.pdf",
        ),
        (
            "Deep Residual Learning for Image Recognition (ResNet)",
            "He et al.",
            2015,
            next(arxiv_shelf),
            1,
            "ResNet_Deep_Residual_Learning.pdf",
            "data/pdfs/arxiv/ResNet_Deep_Residual_Learning.pdf",
        ),
        (
            "LoRA: Low-Rank Adaptation of Large Language Models",
            "Hu et al.",
            2021,
            next(arxiv_shelf),
            1,
            "LoRA_Low_Rank_Adaptation.pdf",
            "data/pdfs/arxiv/LoRA_Low_Rank_Adaptation.pdf",
        ),
        (
            "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
            "Rafailov et al.",
            2023,
            next(arxiv_shelf),
            1,
            "Direct_Preference_Optimization_DPO.pdf",
            "data/pdfs/arxiv/Direct_Preference_Optimization_DPO.pdf",
        ),
        (
            "FlashAttention: Fast and Memory-Efficient Exact Attention",
            "Dao et al.",
            2022,
            next(arxiv_shelf),
            1,
            "FlashAttention_Fast_Efficient_Attention.pdf",
            "data/pdfs/arxiv/FlashAttention_Fast_Efficient_Attention.pdf",
        ),
        (
            "Constitutional AI: Harmlessness from AI Feedback",
            "Bai et al.",
            2022,
            next(arxiv_shelf),
            1,
            "Constitutional_AI_Harmlessness.pdf",
            "data/pdfs/arxiv/Constitutional_AI_Harmlessness.pdf",
        ),
        (
            "PaLM: Scaling Language Modeling with Pathways",
            "Chowdhery et al.",
            2022,
            next(arxiv_shelf),
            1,
            "PaLM_Scaling_Language_Modeling.pdf",
            "data/pdfs/arxiv/PaLM_Scaling_Language_Modeling.pdf",
        ),

        # --- Textbooks (10) shelf C01–C10 ---
        (
            "Think Python 2e",
            "Allen B. Downey",
            2015,
            next(textbook_shelf),
            1,
            "Think_Python_2e.pdf",
            "data/pdfs/textbooks/Think_Python_2e.pdf",
        ),
        (
            "Think Stats 2e",
            "Allen B. Downey",
            2014,
            next(textbook_shelf),
            1,
            "Think_Stats_2e.pdf",
            "data/pdfs/textbooks/Think_Stats_2e.pdf",
        ),
        (
            "Think Bayes 2e",
            "Allen B. Downey",
            2020,
            next(textbook_shelf),
            1,
            "Think_Bayes_2e.pdf",
            "data/pdfs/textbooks/Think_Bayes_2e.pdf",
        ),
        (
            "CS Unplugged",
            "Bell, Witten, Fellows",
            1998,
            next(textbook_shelf),
            1,
            "CS_Unplugged.pdf",
            "data/pdfs/textbooks/CS_Unplugged.pdf",
        ),
        (
            "Linear Algebra Done Correctly",
            "Sheldon Axler",
            2015,
            next(textbook_shelf),
            1,
            "Linear_Algebra_Done_Correctly.pdf",
            "data/pdfs/textbooks/Linear_Algebra_Done_Correctly.pdf",
        ),
        (
            "The Elements of Style",
            "Strunk & White",
            1918,
            next(textbook_shelf),
            1,
            "Elements_of_Style.pdf",
            "data/pdfs/textbooks/Elements_of_Style.pdf",
        ),
        (
            "Flatland: A Romance of Many Dimensions",
            "Edwin A. Abbott",
            1884,
            next(textbook_shelf),
            1,
            "Flatland.txt",
            "data/pdfs/textbooks/Flatland.txt",
        ),
        (
            "Scientific American Supplement No. 460",
            "Various",
            1885,
            next(textbook_shelf),
            1,
            "Scientific_American_1865.txt",
            "data/pdfs/textbooks/Scientific_American_1865.txt",
        ),
        (
            "The War of the Worlds",
            "H. G. Wells",
            1898,
            next(textbook_shelf),
            1,
            "Worlds_in_the_Moon.txt",
            "data/pdfs/textbooks/Worlds_in_the_Moon.txt",
        ),
        (
            "A History of Science — Vol 1",
            "Henry Smith Williams",
            1904,
            next(textbook_shelf),
            1,
            "A_History_of_Science.txt",
            "data/pdfs/textbooks/A_History_of_Science.txt",
        ),
    ]

    for rec in records:
        insert_book(*rec)

    print(f"\nInserted {len(records)} records into books.")



if __name__ == "__main__":
    print("--- Creating database & table ---")
    create_database()
    create_table()

    print("\n--- Seeding books ---")
    seed_books()

    print("\n--- Test search ---")
    for q in ["faraday", "einstein", "attention", "python", "think"]:
        results = search_books(q)
        print(f"\n  Searching for '{q}': {len(results)} hit(s)")
        for r in results:
            print(f"    [{r[0]:>2}] {r[1]:55s} | {r[2]:25s} | {r[3]:4} | {r[4]}")