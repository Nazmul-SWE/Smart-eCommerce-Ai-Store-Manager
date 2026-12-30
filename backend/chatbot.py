"""Module B: store assistant that answers only from products.csv."""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import APIError, Groq

from recommender import Recommender

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BUSY_MESSAGE = "The assistant is busy, try again in a minute."
MAX_HISTORY = 6      # number of old messages sent to the AI
MAX_PRODUCTS = 8     # number of product rows sent to the AI

SYSTEM_PROMPT = """You are a store assistant.
Answer ONLY using the product list below. Never invent products, prices or features.
If the list has nothing that fits, say we don't have it.
For each product you mention, give its ID in square brackets, its price in BDT and its stock.
"Out of stock" means it cannot be bought now.
If the question is not about this store, politely say you can only help with store products.
Keep answers short.

Store categories: {categories}

Product list:
{products}"""

PRICE_PATTERN = re.compile(
    r"(?:under|below|less than|within|up to|cheaper than|max)\s*"
    r"(?:tk\.?|bdt|taka)?\s*(\d[\d,]*)\s*(k\b)?",
    re.IGNORECASE,
)
FOLLOW_UP_PATTERN = re.compile(
    r"^(what about|how about|and\b)|\b(it|them|those|that one|this one|cheaper)\b",
    re.IGNORECASE,
)


class AssistantUnavailable(Exception):
    """Raised when the AI service cannot answer (the API turns this into 503)."""


def find_price_limit(text):
    """'under 3,000' gives 3000 and 'below 3k' gives 3000."""
    match = PRICE_PATTERN.search(text)
    if not match:
        return None
    price = int(match.group(1).replace(",", ""))
    return price * 1000 if match.group(2) else price


def format_row(item):
    stock = f"{item['stock_qty']} in stock" if item["stock_qty"] > 0 else "Out of stock"
    return (f"{item['product_id']} | {item['name']} | {item['category']} | "
            f"{item['color']} | {item['price']} BDT | {stock}")


class StoreAssistant:
    def __init__(self, recommender):
        self.recommender = recommender
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        api_key = os.getenv("GROQ_API_KEY")
        # Without a key the server can still start; only chat is unavailable
        self.client = Groq(api_key=api_key) if api_key else None

    def find_products(self, message, history):
        """Pick the rows that are relevant to this question."""
        query = message
        max_price = find_price_limit(message)

        # A follow-up such as "what about white?" needs the earlier question too
        earlier = [m["content"] for m in history if m["role"] == "user"]
        if earlier and FOLLOW_UP_PATTERN.search(message.strip()):
            query = f"{earlier[-1]} {message}"
            if max_price is None:
                max_price = find_price_limit(earlier[-1])

        # Remove the price phrase so the numbers do not affect text matching
        query = PRICE_PATTERN.sub(" ", query)
        return self.recommender.search(query, top_k=MAX_PRODUCTS, max_price=max_price)

    def ask(self, message, history=None):
        """Return {'reply': str, 'product_ids': list}."""
        if self.client is None:
            raise AssistantUnavailable(BUSY_MESSAGE)

        history = (history or [])[-MAX_HISTORY:]
        matches = self.find_products(message, history)

        products = "\n".join(format_row(item) for item in matches)
        system = SYSTEM_PROMPT.format(
            categories=", ".join(self.recommender.products["category"].unique()),
            products=products or "(no matching products)",
        )
        messages = [{"role": "system", "content": system}, *history,
                    {"role": "user", "content": message}]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.2,
                reasoning_effort="low",
                max_completion_tokens=1024,
            )
        except APIError as error:  # rate limit (429), network or key problem
            print("Groq error:", error)
            raise AssistantUnavailable(BUSY_MESSAGE) from error

        reply = (response.choices[0].message.content or "").strip()
        if not reply:
            raise AssistantUnavailable(BUSY_MESSAGE)
        # Replace special space and hyphen characters with normal ones
        reply = reply.replace("\u202f", " ").replace("\u2011", "-")

        # Only IDs that were really sent to the AI can be returned
        product_ids = [item["product_id"] for item in matches
                       if item["product_id"] in reply or item["name"] in reply]
        return {"reply": reply, "product_ids": product_ids}


if __name__ == "__main__":
    assistant = StoreAssistant(Recommender())
    history = []
    print("Ask about our products. Type 'exit' to stop.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue
        try:
            answer = assistant.ask(question, history)
        except AssistantUnavailable as error:
            print("Assistant:", error)
            continue
        print("Assistant:", answer["reply"])
        print("Product IDs:", answer["product_ids"])
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": answer["reply"]}]