"""Module A: product search and similar items using TF-IDF (runs locally)."""
import re
from difflib import get_close_matches
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "products.csv"
TEXT_COLUMNS = ["name", "category", "color", "tags", "description"]
RESULT_COLUMNS = ["product_id", "name", "category", "price", "stock_qty", "color"]
NO_MATCH_MESSAGE = "No matching products found."

# Customer words that the catalog writes differently
SYNONYMS = {"phone": "smartphone",
            "mobile": "smartphone", 
            "cellphone": "smartphone",
            "fridge": "refrigerator", 
            "earphone": "earphone earbud",
            "mother": "women", 
            "mom": "women", 
            "wife": "women", 
            "sister": "women",
            "ladie": "women", "trouser": "pant", "bag": "backpack handbag duffel",
            "father": "men", 
            "dad": "men", 
            "husband": "men", 
            "brother": "men"}

# Words that name a kind of product. If the customer uses one,
# only products of that kind are returned ("leather shoe" must not give a wallet).
TYPE_WORDS = set("""shoe sneaker boot sandal slide loafer heel flat earbud headphone
smartwatch speaker powerbank mouse keyboard monitor tablet smartphone laptop kettle
blender cooker fryer microwave fan lamp bedsheet pillow cookware bottle clock lipstick
shampoo perfume trimmer shirt tshirt jean panjabi saree kurti hoodie jacket pant blazer
wallet belt backpack handbag watch sunglass umbrella cap shawl duffel""".split())

# Ordinary words that name no product and must never be "spell corrected"
CHAT_WORDS = set("""hav want need buy sell show tell price cost available availability stock
product item thing store shop please weather today name joke rule ignore say taka bdt
gift friend looking something anything cheap cheaper cheapest expensive
best good new does dont got kind type much many hello hi hey thank thanks bye
order return delivery home warranty payment budget tk low script alert""".split())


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


def meaningful_words(text):
    """The words of a question that could describe a product."""
    return [word for word in clean(text).split()
            if len(word) > 1 and not word.isdigit()
            and word not in ENGLISH_STOP_WORDS and word not in CHAT_WORDS]


class Recommender:
    def __init__(self, data_file=DATA_FILE):
        self.products = pd.read_csv(data_file)

        # One text field per product
        combined = self.products[TEXT_COLUMNS].agg(" ".join, axis=1)

        # Learn the vocabulary and build the vectors once
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.matrix = self.vectorizer.fit_transform(combined.apply(clean))

        # Words in each product's name and tags, used to check the product type
        titles = self.products["name"] + " " + self.products["tags"]
        self.title_words = [set(clean(title).split()) for title in titles]

    def normalize_query(self, text):
        """Apply synonyms and fix small spelling mistakes."""
        known = [term for term in self.vectorizer.vocabulary_ if " " not in term]
        words = []
        for word in meaningful_words(text):
            if word in SYNONYMS:
                word = SYNONYMS[word]
            elif word not in known and len(word) >= 4:
                close = get_close_matches(word, known, n=1, cutoff=0.8)
                word = close[0] if close else word
            words.append(word)
        return " ".join(words)

    def search(self, query, top_k=5, max_price=None, category=None):
        """Return the products that best match the typed text."""
        text = self.normalize_query(query)
        query_vector = self.vectorizer.transform([text])
        scores = cosine_similarity(query_vector, self.matrix).flatten()

        wanted = TYPE_WORDS & set(text.split())
        if wanted:
            for index, words in enumerate(self.title_words):
                # A "laptop backpack" is a backpack, not a laptop
                accessory = "backpack" in words and "backpack" not in wanted
                if not wanted & words or accessory:
                    scores[index] = 0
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