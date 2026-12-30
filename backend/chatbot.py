"""Module B: store assistant that answers only from products.csv."""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import APIError, Groq

from recommender import Recommender, meaningful_words

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BUSY_MESSAGE = "The assistant is busy, try again in a minute."
MAX_HISTORY = 6      # number of old messages sent to the AI
MAX_PRODUCTS = 8     # number of product rows sent to the AI

SYSTEM_PROMPT = """You are a friendly store assistant.

Rules:
1. Use ONLY the product list below. Never invent products, prices or features.
2. Recommend only products of the type the customer asked for. Check the name and tags.
   For example, a casual sneaker is not a running shoe.
3. If a product of the right type is out of stock, still mention it and say it is out of stock.
4. If the customer names a product and nothing in the list is that type,
   reply: "Sorry, we don't have that in our store."
5. Only for questions unrelated to this store (weather, jokes, news, maths), reply:
   "I can only help with questions about our store products."
8. Questions about the store (how many products, which categories) are answered
   from the store facts. If asked your name, say you are the store assistant.
9. For a gift or suggestion without a budget, ask one short question about the budget.
   Once you know the budget, suggest up to 3 products from the list.
10. If the message is unreadable, ask the customer to rephrase it.
11. Customers may make spelling mistakes. Read the intended meaning.
12. Mention every product in the list that fits the request, up to 5.
13. Write plain text without ** or headings. Write each ID only once, in square brackets.
6. A follow-up such as "what about white?" keeps the earlier product type and price limit
   and changes only what the customer now names.
7. Answer in short sentences, not as a copy of the list.
   Give each product's ID in square brackets, its price in BDT and its stock.

Store facts: {facts}

Product list:
{products}"""

CHEAPEST_PATTERN = re.compile(r"cheap(est)?\b|lowest price|low price", re.IGNORECASE)
EXPENSIVE_PATTERN = re.compile(r"most expensive|costliest|highest price", re.IGNORECASE)
PRICE_PATTERN = re.compile(
    r"(?:under|below|less than|within|up to|cheaper than|max)\s*"
    r"(?:tk\.?|bdt|taka)?\s*(\d[\d,]*)\s*(k\b)?",
    re.IGNORECASE,
)
FOLLOW_UP_PATTERN = re.compile(
    r"^(what about|how about|and\b)|\b(it|them|those|that one|this one|cheaper)\b",
    re.IGNORECASE,
)


# A message that is only a number, such as "5000" or "5k taka"
BUDGET_PATTERN = re.compile(
    r"^\s*(?:tk\.?|bdt|taka)?\s*(\d[\d,]*)\s*(k)?\s*(?:tk|bdt|taka)?\s*[.!]?\s*$",
    re.IGNORECASE,
)
NEW_REQUEST_PATTERN = re.compile(
    r"^(do|does|is|are|what|which|how|can|show|i need|i want)\b|\byou have\b",
    re.IGNORECASE,
)


class AssistantUnavailable(Exception):
    """Raised when the AI service cannot answer (the API turns this into 503)."""


def find_price_limit(text):
    """'under 3,000' gives 3000 and 'below 3k' gives 3000."""
    match = BUDGET_PATTERN.match(text) or PRICE_PATTERN.search(text)
    if not match:
        return None
    price = int(match.group(1).replace(",", ""))
    return price * 1000 if match.group(2) else price


def is_follow_up(message, last_reply):
    """Does this message only make sense together with the earlier question?"""
    message = message.strip()
    if FOLLOW_UP_PATTERN.search(message) or BUDGET_PATTERN.match(message):
        return True
    # Only a price, such as "under 500"
    if find_price_limit(message) and not meaningful_words(PRICE_PATTERN.sub(" ", message)):
        return True
    # An answer to a question that the assistant asked
    return "?" in last_reply[-120:] and not NEW_REQUEST_PATTERN.search(message)


def format_row(item):
    stock = f"{item['stock_qty']} in stock" if item["stock_qty"] > 0 else "Out of stock"
    return (f"{item['product_id']} | {item['name']} | {item['category']} | "
            f"{item['color']} | {item['price']} BDT | {stock} | tags: {item['tags']}")


class StoreAssistant:
    def __init__(self, recommender):
        self.recommender = recommender
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        api_key = os.getenv("GROQ_API_KEY")
        # Without a key the server can still start; only chat is unavailable
        self.client = Groq(api_key=api_key) if api_key else None

        products = recommender.products
        self.tags = dict(zip(products["product_id"], products["tags"]))
        # Longest first, so that "Sky Blue" is matched before "Blue"
        colors = sorted(products["color"].unique(), key=len, reverse=True)
        self.color_pattern = re.compile(
            r"\b(" + "|".join(colors) + r")\b", re.IGNORECASE)

    def find_products(self, message, history):
        """Pick the rows that are relevant to this question."""
        # Rebuild what the customer is talking about from the earlier turns
        topic, budget, last_reply = "", None, ""
        for turn in history + [{"role": "user", "content": message}]:
            text = turn["content"]
            if turn["role"] == "assistant":
                last_reply = text
                continue
            price = find_price_limit(text)
            words = "" if BUDGET_PATTERN.match(text) else text
            if topic and is_follow_up(text, last_reply):
                # A new colour replaces the old colour
                if self.color_pattern.search(words):
                    topic = self.color_pattern.sub(" ", topic)
                topic = f"{topic} {words}"
                budget = price if price is not None else budget
            else:
                topic, budget = words, price
        query, max_price = topic, budget

        # Remove the price phrase so the numbers do not affect text matching
        query = PRICE_PATTERN.sub(" ", query)
        cheapest = CHEAPEST_PATTERN.search(message)
        expensive = EXPENSIVE_PATTERN.search(message)
        if not (cheapest or expensive or max_price is not None):
            return self.recommender.search(query, top_k=MAX_PRODUCTS)

        # Price questions: collect every match first, then order by price
        products = self.recommender.products
        if meaningful_words(query):
            found = self.recommender.search(
                query, top_k=len(products), max_price=max_price)
            if (cheapest or expensive) and found:
                # Drop weak matches that only share a colour or one small word
                limit = found[0]["similarity_score"] * 0.5
                found = [item for item in found if item["similarity_score"] >= limit]
        else:  # only a price, such as "under 500"
            found = products.to_dict("records")
            if max_price is not None:
                found = [item for item in found if item["price"] <= max_price]

        if cheapest or expensive:
            found = sorted(found, key=lambda item: item["price"], reverse=bool(expensive))
        elif not meaningful_words(query):
            found = sorted(found, key=lambda item: item["price"])
        return found[:MAX_PRODUCTS]

    def store_facts(self):
        products = self.recommender.products
        counts = ", ".join(f"{name} {count}" for name, count
                           in products["category"].value_counts().items())
        return f"{len(products)} products in total. Products per category: {counts}."

    def ask(self, message, history=None):
        """Return {'reply': str, 'product_ids': list}."""
        if self.client is None:
            raise AssistantUnavailable(BUSY_MESSAGE)

        history = (history or [])[-MAX_HISTORY:]
        matches = self.find_products(message, history)

        products = "\n".join(
            format_row({**item, "tags": self.tags[item["product_id"]]})
            for item in matches)
        system = SYSTEM_PROMPT.format(
            facts=self.store_facts(),
            products=products or "(no matching products)",
        )
        messages = [{"role": "system", "content": system}, *history,
                    {"role": "user", "content": message}]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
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