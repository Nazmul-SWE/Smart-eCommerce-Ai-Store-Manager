"""Module A: product search and similar items using TF-IDF (runs locally)."""
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "products.csv"
TEXT_COLUMNS = ["name", "category", "color", "tags", "description"]
RESULT_COLUMNS = ["product_id", "name", "category", "price", "stock_qty", "color"]
NO_MATCH_MESSAGE = "No matching products found."


def singular(word):
    """Very small plural rule, so that 'shoes' matches 'shoe'."""
    if word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def clean(text):
    """Lowercase, remove punctuation and normalise plurals."""
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return " ".join(singular(word) for word in words)


class Recommender:
    def __init__(self, data_file=DATA_FILE):
        self.products = pd.read_csv(data_file)

        # One text field per product
        combined = self.products[TEXT_COLUMNS].agg(" ".join, axis=1)

        # Learn the vocabulary and build the vectors once
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.matrix = self.vectorizer.fit_transform(combined.apply(clean))

    def search(self, query, top_k=5, max_price=None, category=None):
        """Return the products that best match the typed text."""
        query_vector = self.vectorizer.transform([clean(query)])
        scores = cosine_similarity(query_vector, self.matrix).flatten()
        return self._rank(scores, top_k, max_price, category)

    def similar(self, product_id, top_k=5, max_price=None, category=None):
        """Return the products most like the given one, never itself."""
        matches = self.products.index[self.products["product_id"] == product_id]
        if len(matches) == 0:
            raise KeyError(f"Unknown product_id: {product_id}")

        scores = cosine_similarity(self.matrix[matches[0]], self.matrix).flatten()
        return self._rank(scores, top_k, max_price, category, exclude_id=product_id)

    def _rank(self, scores, top_k, max_price, category, exclude_id=None):
        """Attach scores, apply filters, sort and keep the top results."""
        table = self.products.assign(similarity_score=scores.round(4))
        table = table[table["similarity_score"] > 0]

        if exclude_id is not None:
            table = table[table["product_id"] != exclude_id]
        if max_price is not None:
            table = table[table["price"] <= max_price]
        if category:
            table = table[table["category"].str.lower() == category.lower()]

        table = table.sort_values("similarity_score", ascending=False).head(top_k)
        return table[RESULT_COLUMNS + ["similarity_score"]].to_dict("records")


def show(title, results):
    print(f"\n--- {title} ---")
    if not results:
        print(NO_MATCH_MESSAGE)
    for item in results:
        print(
            f"{item['product_id']}  {item['similarity_score']:.2f}  "
            f"{item['price']:>6} BDT  stock {item['stock_qty']:>2}  {item['name']}"
        )


if __name__ == "__main__":
    recommender = Recommender()
    show("black leather shoe", recommender.search("black leather shoe"))
    show("black leather shoes", recommender.search("black leather shoes"))
    show("shoe, Footwear, max 3000",
         recommender.search("shoe", max_price=3000, category="Footwear"))
    show("similar to P104", recommender.similar("P104"))
    show("no match: xyzabc", recommender.search("xyzabc"))
    try:
        recommender.similar("P999")
    except KeyError as error:
        print("\nUnknown ID handled:", error)