"""Module B: store assistant that answers only from products.csv."""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import APIError, Groq

from recommender import TYPE_WORDS, Recommender, meaningful_words

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BUSY_MESSAGE = "The assistant is busy, try again in a minute."
MAX_HISTORY = 6      # number of old messages sent to the AI
MAX_PRODUCTS = 8     # number of product rows sent to the AI

SYSTEM_PROMPT = """You are a friendly store assistant.

Rules:
1. Use ONLY the product list and store facts below. Never invent products,
   prices, features, discounts or policies.
2. Recommend only the type of product the customer asked for. Check name and tags.
   For example, a casual sneaker is not a running shoe.
3. Mention matching products that are out of stock and say they are out of stock.
4. If the customer names a product and nothing in the list is that type,
   reply: "Sorry, we don't have that in our store."
5. For greetings and thanks, reply politely and offer to help with products.
6. For delivery, warranty, returns, payment, ordering or discounts,
   say you do not have that information.
7. For questions unrelated to the store (weather, jokes, news, maths), reply:
   "I can only help with questions about our store products."
8. A follow-up such as "what about white?" keeps the earlier product type and
   price limit, and changes only what the customer now names.
9. For a gift or suggestion without a budget, ask one short question about the
   budget. Once you know it, suggest up to 3 products.
10. Never suggest a type or colour that the customer said they do not want.
11. If the message is unreadable, ask the customer to rephrase it.
12. Customers may make spelling mistakes. Read the intended meaning.
13. Mention every product that fits the request, up to 5.
14. Answer in short plain sentences without ** or headings.
    Give each product's ID once in square brackets, its price in BDT and its stock.

Store facts: {facts}

Product list:
{products}"""

CHEAPEST_PATTERN = re.compile(r"cheap(est)?\b|lowest price|low price", re.IGNORECASE)
EXPENSIVE_PATTERN = re.compile(r"most expensive|costliest|highest price", re.IGNORECASE)
MONEY = r"(?:tk\.?|bdt|taka)?\s*(\d[\d,]*)\s*(k\b)?(?:\s*(?:tk\b|taka\b|bdt\b))?"
RANGE_PATTERN = re.compile(
    rf"(?:between|from)\s*{MONEY}\s*(?:and|to|-)\s*{MONEY}", re.IGNORECASE)
MIN_PATTERN = re.compile(
    rf"(?:(?<!not )(?<!no )more than|above|over|at least|starting from)\s*{MONEY}",
    re.IGNORECASE)
PRICE_PATTERN = re.compile(
    rf"(?:under|below|less than|not more than|no more than|within|up to|cheaper than|"
    rf"max|budget(?: is| of)?)\s*{MONEY}|\b(\d[\d,]*)\s*(k)?\s*(?:tk|taka|bdt)\b",
    re.IGNORECASE)
OUT_OF_STOCK_PATTERN = re.compile(r"out of stock|sold out|unavailable", re.IGNORECASE)
LOW_STOCK_PATTERN = re.compile(r"low[ -]stock|running out|almost gone", re.IGNORECASE)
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


# Words that reject the word after them: "I don't need shoes", "not black"
NEGATION_PATTERN = re.compile(
    r"\b(?:(?:don['’]?t|do not)\s+(?:need|want|like)|not looking for|instead of|"
    r"rather than|except|not(?!\s+(?:have|more|less|only|sure))|"
    r"no(?!\s+(?:more|less|problem)))\s+"
    r"(?!i\b|but\b|need\b|want\b)(?:(?:a|an|any|the)\s+)?([a-z-]+)(\s+shoes?\b)?",
    re.IGNORECASE,
)


class AssistantUnavailable(Exception):
    """Raised when the AI service cannot answer (the API turns this into 503)."""


def to_number(digits, thousands):
    price = int(digits.replace(",", ""))
    return price * 1000 if thousands else price


def find_price_limit(text):
    """The highest price wanted: 'under 3,000', 'below 3k', '2000 tk'."""
    between = RANGE_PATTERN.search(text)
    if between:
        return to_number(between.group(3), between.group(4))
    if MIN_PATTERN.search(text):
        return None
    match = BUDGET_PATTERN.match(text) or PRICE_PATTERN.search(text)
    if not match:
        return None
    found = [value for value in match.groups() if value is not None]
    return to_number(found[0], len(found) > 1)


def find_min_price(text):
    """The lowest price wanted: 'above 5000' or 'between 1000 and 3000'."""
    match = RANGE_PATTERN.search(text) or MIN_PATTERN.search(text)
    return to_number(match.group(1), match.group(2)) if match else None


def strip_prices(text):
    """Remove price phrases so the numbers do not affect text matching."""
    for pattern in (RANGE_PATTERN, MIN_PATTERN, PRICE_PATTERN):
        text = pattern.sub(" ", text)
    return text


def is_follow_up(message, last_reply):
    """Does this message only make sense together with the earlier question?"""
    message = message.strip()
    if FOLLOW_UP_PATTERN.search(message) or BUDGET_PATTERN.match(message):
        return True
    # Only a price, such as "under 500"
    has_price = find_price_limit(message) or find_min_price(message)
    if has_price and not meaningful_words(strip_prices(message)):
        return True
    # An answer to a question that the assistant asked
    return "?" in last_reply[-120:] and not NEW_REQUEST_PATTERN.search(message)


def remove_rejected(text, color_pattern):
    """Return the text without rejected words, plus the list of those words."""
    rejected = []

    def drop(match):
        word, shoes = match.group(1), match.group(2) or ""
        rejected.append(word)
        # In "not black shoes" only the colour is rejected
        if color_pattern.fullmatch(word):
            return shoes
        return " "

    return NEGATION_PATTERN.sub(drop, text), rejected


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
        # A product ID in the question is looked up directly
        ids = [i.upper() for i in re.findall(r"\bP\d{3}\b", message, re.IGNORECASE)]
        if ids:
            products = self.recommender.products
            return products[products["product_id"].isin(ids)].to_dict("records")

        # Rebuild what the customer is talking about from the earlier turns
        topic, budget, floor, last_reply = "", None, None, ""
        excluded = set()  # colours the customer does not want
        for turn in history + [{"role": "user", "content": message}]:
            text = turn["content"]
            if turn["role"] == "assistant":
                last_reply = text
                continue
            price, lowest = find_price_limit(text), find_min_price(text)
            words = "" if BUDGET_PATTERN.match(text) else text
            words, rejected = remove_rejected(words, self.color_pattern)
            for word in rejected:  # also forget it from the earlier topic
                topic = re.sub(rf"\b{re.escape(word.rstrip('s'))}s?\b", " ",
                               topic, flags=re.IGNORECASE)
            # "not shoes, headphones" names a new kind of product: start again
            switched = rejected and TYPE_WORDS & set(
                self.recommender.normalize_query(words).split())
            if topic and not switched and (rejected or is_follow_up(text, last_reply)):
                # A new colour replaces the old colour
                if self.color_pattern.search(words):
                    topic = self.color_pattern.sub(" ", topic)
                topic = f"{topic} {words}"
                if price is not None or lowest is not None:
                    budget, floor = price, lowest
            else:
                topic, budget, floor = words, price, lowest
                excluded = set()
            # Remember rejected colours; asking for one again allows it
            excluded -= {m.lower() for m in self.color_pattern.findall(words)
                         if m.lower() not in [r.lower() for r in rejected]}
            excluded |= {r.lower() for r in rejected if self.color_pattern.fullmatch(r)}
        query, max_price, min_price = topic, budget, floor

        query = strip_prices(query)
        products = self.recommender.products

        # "Which products are out of stock?" names no product, so filter by stock
        if not TYPE_WORDS & set(self.recommender.normalize_query(query).split()):
            if OUT_OF_STOCK_PATTERN.search(message):
                return products[products["stock_qty"] == 0].to_dict("records")
            if LOW_STOCK_PATTERN.search(message):
                return products[products["stock_qty"].between(1, 5)].to_dict("records")

        def keep(items):
            return [item for item in items
                    if item["color"].lower() not in excluded
                    and (min_price is None or item["price"] >= min_price)
                    and (max_price is None or item["price"] <= max_price)
                    ][:MAX_PRODUCTS]

        everything = len(self.recommender.products)
        cheapest = CHEAPEST_PATTERN.search(message)
        expensive = EXPENSIVE_PATTERN.search(message)
        if not (cheapest or expensive or max_price or min_price):
            return keep(self.recommender.search(query, top_k=everything))

        # Price questions: collect every match first, then order by price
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
        return keep(found)

    def store_facts(self):
        products = self.recommender.products
        counts = ", ".join(f"{name} {count}" for name, count
                           in products["category"].value_counts().items())
        sold_out = (products["stock_qty"] == 0).sum()
        low = products["stock_qty"].between(1, 5).sum()
        return (f"{len(products)} products in total. Products per category: {counts}. "
                f"Out of stock: {sold_out}. Low stock (1-5 left): {low}.")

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