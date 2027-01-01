"""Module B: store assistant that answers only from products.csv."""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import APIError, Groq

from chat_text import ID_PATTERN, find_ids, find_min_price, find_price_limit
from product_finder import ProductFinder
from recommender import Recommender

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BUSY_MESSAGE = "The assistant is busy, try again in a minute."
NOT_SOLD_MESSAGE = "Sorry, we don't have that in our store."
MAX_HISTORY = 6  # number of old messages sent to the AI

# An amount of money written in a reply: "22,000 BDT" or "BDT 22,000"
REPLY_PRICE_PATTERN = re.compile(
    r"(?:\bBDT|\bTk\.?)\s*(\d[\d,]*)|(\d[\d,]*)\s*(?:BDT|Tk|taka)\b", re.IGNORECASE)

# The instructions that the AI must follow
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


class AssistantUnavailable(Exception):
    """Raised when the AI service cannot answer (the API turns this into 503)."""


def stock_text(quantity):
    return f"{quantity} in stock" if quantity > 0 else "Out of stock"


class StoreAssistant:
    def __init__(self, recommender):
        self.products = recommender.products
        self.finder = ProductFinder(recommender)
        self.tags = dict(zip(self.products["product_id"], self.products["tags"]))
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        # Without a key the server can still start; only chat is unavailable
        api_key = os.getenv("GROQ_API_KEY")
        self.client = Groq(api_key=api_key) if api_key else None

    def ask(self, message, history=None):
        """Return {'reply': str, 'product_ids': list}."""
        if self.client is None:
            raise AssistantUnavailable(BUSY_MESSAGE)
        history = (history or [])[-MAX_HISTORY:]

        # Step 1: find the matching products in our own data
        matches = self.finder.find(message, history)

        # An ID that does not exist is answered here, without asking the AI
        ids = find_ids(message)
        if ids and not matches:
            reply = f"There is no product with ID {', '.join(ids)} in our store."
            return {"reply": reply, "product_ids": []}

        # Step 2: ask the AI, giving it only those products
        reply = self._ask_ai(message, history, matches)

        # Step 3: never show a product or price that did not come from our data
        if not self._is_grounded(reply, matches, message, history):
            print("Blocked an invented answer:", reply)
            reply = self._safe_reply(matches)

        # Only IDs of products that were really sent to the AI are returned
        product_ids = [item["product_id"] for item in matches
                       if item["product_id"] in reply or item["name"] in reply]
        return {"reply": reply, "product_ids": product_ids}

    #Talking to the AI
    def _ask_ai(self, message, history, matches):
        rows = "\n".join(self._format_row(item) for item in matches)
        system = SYSTEM_PROMPT.format(
            facts=self._store_facts(),
            products=rows or "(no matching products)")
        messages = [{"role": "system", "content": system},
                    *history,
                    {"role": "user", "content": message}]
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,           # same question, steady answer
                reasoning_effort="low",
                max_completion_tokens=1024)
        except APIError as error:  # rate limit (429), network or key problem
            print("Groq error:", error)
            raise AssistantUnavailable(BUSY_MESSAGE) from error

        reply = (response.choices[0].message.content or "").strip()
        if not reply:
            raise AssistantUnavailable(BUSY_MESSAGE)
        # Replace special space and hyphen characters with normal ones
        return reply.replace("\u202f", " ").replace("\u2011", "-")

    def _format_row(self, item):
        """One product as one line of text for the AI."""
        return (f"{item['product_id']} | {item['name']} | {item['category']} | "
                f"{item['color']} | {item['price']} BDT | "
                f"{stock_text(item['stock_qty'])} | tags: {self.tags[item['product_id']]}")

    def _store_facts(self):
        products = self.products
        counts = ", ".join(f"{name} {count}" for name, count
                           in products["category"].value_counts().items())
        sold_out = (products["stock_qty"] == 0).sum()
        low = products["stock_qty"].between(1, 5).sum()
        return (f"{len(products)} products in total. Products per category: {counts}. "
                f"Out of stock: {sold_out}. Low stock (1-5 left): {low}.")

    #Safety check
    def _is_grounded(self, reply, matches, message, history):
        """False if the reply shows a product ID or price that we did not give."""
        # Products from earlier in the chat may be mentioned again
        earlier_ids = {found.upper() for turn in history
                       for found in ID_PATTERN.findall(turn["content"])}
        earlier = self.products[self.products["product_id"].isin(earlier_ids)]
        rows = matches + earlier.to_dict("records")

        allowed_ids = {row["product_id"] for row in rows}
        if any(found.upper() not in allowed_ids for found in ID_PATTERN.findall(reply)):
            return False

        allowed_prices = {int(row["price"]) for row in rows}
        # The customer's own numbers may be repeated, such as "under 2,000 BDT"
        customer_texts = [message] + [turn["content"] for turn in history
                                      if turn["role"] == "user"]
        for text in customer_texts:
            allowed_prices |= {int(number.replace(",", ""))
                               for number in re.findall(r"\d[\d,]*", text)}
            allowed_prices |= {price for price in
                               (find_price_limit(text), find_min_price(text)) if price}

        return all(int((first or second).replace(",", "")) in allowed_prices
                   for first, second in REPLY_PRICE_PATTERN.findall(reply))

    def _safe_reply(self, matches):
        """An answer built only from the data, used when the AI invents something."""
        if not matches:
            return NOT_SOLD_MESSAGE
        lines = [f"[{item['product_id']}] {item['name']} - {item['price']:,} BDT - "
                 f"{stock_text(item['stock_qty'])}" for item in matches[:5]]
        return "Here is what I found:\n" + "\n".join(lines)


def main():
    """Chat in the terminal, for testing."""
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


if __name__ == "__main__":
    main()