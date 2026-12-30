"""Classifies a user question into 'catalog' or 'document' intent."""

CATALOG_PHRASES = [
    "do we have", "is there", "in the library", "catalog",
    "shelf", "available", "book called", "book by",
    "any book", "find me a book",
]

# Route to document even if catalog keywords also match
DOCUMENT_OVERRIDE_PHRASES = [
    "who is the author", "who are the authors", "according to",
    "in the context of", "based on the text", "what does the",
    "what is the subtitle", "what is the title",
]

DOCUMENT_PHRASES = [
    "explain", "what does", "describe", "summarize",
    "what is", "how does", "define", "according to",
    "tell me about", "difference between", "compare",
]

CATALOG_KEYWORDS = [
    "book", "books", "shelf", "catalog", "author",
    "title", "edition", "copy", "copies", "available",
    "library", "section", "location", "pdf", "filename",
    "do we have", "is there", "who wrote", "find me",
]

DOCUMENT_KEYWORDS = [
    "explain", "describe", "summarize", "define",
    "what is", "how does", "what does", "according to",
    "tell me", "difference", "compare", "meaning",
    "overview", "concept", "theory", "example",
    "reason", "why is", "how come",
]


def classify_intent(question: str) -> str:
    q = question.lower()

    # Document overrides take precedence
    for phrase in DOCUMENT_OVERRIDE_PHRASES:
        if phrase in q:
            return "document"

    catalog_hits = 0
    for phrase in CATALOG_PHRASES:
        if phrase in q:
            catalog_hits += 1

    doc_hits = 0
    for phrase in DOCUMENT_PHRASES:
        if phrase in q:
            doc_hits += 1

    if catalog_hits > 0 and doc_hits == 0:
        return "catalog"
    if doc_hits > 0 and catalog_hits == 0:
        return "document"

    kw_catalog = sum(1 for kw in CATALOG_KEYWORDS if kw in q)
    kw_doc = sum(1 for kw in DOCUMENT_KEYWORDS if kw in q)

    if kw_catalog > kw_doc:
        return "catalog"
    return "document"


def get_confidence(question: str) -> float:
    q = question.lower()

    phrase_catalog = sum(1 for p in CATALOG_PHRASES if p in q)
    phrase_doc = sum(1 for p in DOCUMENT_PHRASES if p in q)

    kw_catalog = sum(1 for kw in CATALOG_KEYWORDS if kw in q)
    kw_doc = sum(1 for kw in DOCUMENT_KEYWORDS if kw in q)

    diff = abs((phrase_catalog + kw_catalog) - (phrase_doc + kw_doc))
    total = (phrase_catalog + kw_catalog) + (phrase_doc + kw_doc)

    if total == 0:
        return 0.0
    if diff > 2:
        return 0.9
    if diff > 1:
        return 0.7
    if diff > 0:
        return 0.5
    return 0.3