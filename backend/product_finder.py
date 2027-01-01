"""Choose the product rows that match the conversation."""
import re

from chat_text import (BUDGET_PATTERN, find_ids, find_min_price, find_price_limit,
                       is_follow_up, remove_rejected, strip_prices)
from recommender import TYPE_WORDS, meaningful_words

MAX_PRODUCTS = 8  # number of product rows sent to the AI

CHEAPEST_PATTERN = re.compile(r"cheap(est)?\b|lowest price|low price", re.IGNORECASE)
EXPENSIVE_PATTERN = re.compile(r"most expensive|costliest|highest price", re.IGNORECASE)
OUT_OF_STOCK_PATTERN = re.compile(r"out of stock|sold out|unavailable", re.IGNORECASE)
LOW_STOCK_PATTERN = re.compile(r"low[ -]stock|running out|almost gone", re.IGNORECASE)


class ProductFinder:
    def __init__(self, recommender):
        self.recommender = recommender
        self.products = recommender.products
        # Longest first, so that "Sky Blue" is matched before "Blue"
        colors = sorted(self.products["color"].unique(), key=len, reverse=True)
        self.color_pattern = re.compile(
            r"\b(" + "|".join(colors) + r")\b", re.IGNORECASE)

    def find(self, message, history):
        """Return the product rows that are relevant to this message."""
        # 1. A product ID is looked up directly
        ids = find_ids(message)
        if ids:
            return self._rows(self.products["product_id"].isin(ids))

        # 2. Work out what the customer wants, using the earlier messages too
        query, max_price, min_price, excluded = self._read_conversation(message, history)
        query = strip_prices(query)

        # 3. "Which products are out of stock?" names no product
        if not self._names_a_type(query):
            if OUT_OF_STOCK_PATTERN.search(message):
                return self._rows(self.products["stock_qty"] == 0)
            if LOW_STOCK_PATTERN.search(message):
                return self._rows(self.products["stock_qty"].between(1, 5))

        # 4. Search, by price if the customer asked about price
        cheapest = CHEAPEST_PATTERN.search(message)
        expensive = EXPENSIVE_PATTERN.search(message)
        if cheapest or expensive or max_price or min_price:
            found = self._search_by_price(query, max_price, cheapest, expensive)
        else:
            found = self.recommender.search(query, top_k=len(self.products))

        # 5. Remove unwanted colours and prices
        return [item for item in found
                if item["color"].lower() not in excluded
                and (min_price is None or item["price"] >= min_price)
                and (max_price is None or item["price"] <= max_price)
                ][:MAX_PRODUCTS]

    def _rows(self, condition):
        return self.products[condition].to_dict("records")

    def _names_a_type(self, text):
        """True if the text names a kind of product, such as 'shoe'."""
        words = self.recommender.normalize_query(text).split()
        return bool(TYPE_WORDS & set(words))

    def _read_conversation(self, message, history):
        """Go through the customer's messages, oldest first."""
        topic, max_price, min_price, last_reply = "", None, None, ""
        excluded = set()  # colours the customer does not want

        for turn in history + [{"role": "user", "content": message}]:
            text = turn["content"]
            if turn["role"] == "assistant":
                last_reply = text
                continue

            new_max, new_min = find_price_limit(text), find_min_price(text)
            words = "" if BUDGET_PATTERN.match(text) else text
            words, rejected = remove_rejected(words, self.color_pattern)

            for word in rejected:  # also forget it from the earlier topic
                topic = re.sub(rf"\b{re.escape(word.rstrip('s'))}s?\b", " ",
                               topic, flags=re.IGNORECASE)

            # "not shoes, headphones" names a new kind of product: start again
            switched = rejected and self._names_a_type(words)
            continues = rejected or is_follow_up(text, last_reply)

            if topic and continues and not switched:
                if self.color_pattern.search(words):  # new colour replaces old
                    topic = self.color_pattern.sub(" ", topic)
                topic = f"{topic} {words}"
                if new_max is not None or new_min is not None:
                    max_price, min_price = new_max, new_min
            else:  # a new request
                topic, max_price, min_price = words, new_max, new_min
                excluded = set()

            # Remember rejected colours; asking for one again allows it
            rejected_lower = {word.lower() for word in rejected}
            wanted = {color.lower() for color in self.color_pattern.findall(words)}
            excluded -= wanted - rejected_lower
            excluded |= {word for word in rejected_lower
                         if self.color_pattern.fullmatch(word)}

        return topic, max_price, min_price, excluded

    def _search_by_price(self, query, max_price, cheapest, expensive):
        """Collect every match first, then order by price."""
        has_words = meaningful_words(query)

        if has_words:
            found = self.recommender.search(
                query, top_k=len(self.products), max_price=max_price)
            if (cheapest or expensive) and found:
                # Drop weak matches that only share a colour or one small word
                limit = found[0]["similarity_score"] * 0.5
                found = [item for item in found if item["similarity_score"] >= limit]
        else:  # only a price, such as "under 500"
            found = self.products.to_dict("records")
            if max_price is not None:
                found = [item for item in found if item["price"] <= max_price]

        if cheapest or expensive:
            return sorted(found, key=lambda item: item["price"], reverse=bool(expensive))
        if not has_words:
            return sorted(found, key=lambda item: item["price"])
        return found"""Choose the product rows that match the conversation."""
import re

from chat_text import (BUDGET_PATTERN, find_ids, find_min_price, find_price_limit,
                       is_follow_up, remove_rejected, strip_prices)
from recommender import TYPE_WORDS, meaningful_words

MAX_PRODUCTS = 8  # number of product rows sent to the AI

CHEAPEST_PATTERN = re.compile(r"cheap(est)?\b|lowest price|low price", re.IGNORECASE)
EXPENSIVE_PATTERN = re.compile(r"most expensive|costliest|highest price", re.IGNORECASE)
OUT_OF_STOCK_PATTERN = re.compile(r"out of stock|sold out|unavailable", re.IGNORECASE)
LOW_STOCK_PATTERN = re.compile(r"low[ -]stock|running out|almost gone", re.IGNORECASE)


class ProductFinder:
    def __init__(self, recommender):
        self.recommender = recommender
        self.products = recommender.products
        # Longest first, so that "Sky Blue" is matched before "Blue"
        colors = sorted(self.products["color"].unique(), key=len, reverse=True)
        self.color_pattern = re.compile(
            r"\b(" + "|".join(colors) + r")\b", re.IGNORECASE)

    def find(self, message, history):
        """Return the product rows that are relevant to this message."""
        # 1. A product ID is looked up directly
        ids = find_ids(message)
        if ids:
            return self._rows(self.products["product_id"].isin(ids))

        # 2. Work out what the customer wants, using the earlier messages too
        query, max_price, min_price, excluded = self._read_conversation(message, history)
        query = strip_prices(query)

        # 3. "Which products are out of stock?" names no product
        if not self._names_a_type(query):
            if OUT_OF_STOCK_PATTERN.search(message):
                return self._rows(self.products["stock_qty"] == 0)
            if LOW_STOCK_PATTERN.search(message):
                return self._rows(self.products["stock_qty"].between(1, 5))

        # 4. Search, by price if the customer asked about price
        cheapest = CHEAPEST_PATTERN.search(message)
        expensive = EXPENSIVE_PATTERN.search(message)
        if cheapest or expensive or max_price or min_price:
            found = self._search_by_price(query, max_price, cheapest, expensive)
        else:
            found = self.recommender.search(query, top_k=len(self.products))

        # 5. Remove unwanted colours and prices
        return [item for item in found
                if item["color"].lower() not in excluded
                and (min_price is None or item["price"] >= min_price)
                and (max_price is None or item["price"] <= max_price)
                ][:MAX_PRODUCTS]

    def _rows(self, condition):
        return self.products[condition].to_dict("records")

    def _names_a_type(self, text):
        """True if the text names a kind of product, such as 'shoe'."""
        words = self.recommender.normalize_query(text).split()
        return bool(TYPE_WORDS & set(words))

    def _read_conversation(self, message, history):
        """Go through the customer's messages, oldest first."""
        topic, max_price, min_price, last_reply = "", None, None, ""
        excluded = set()  # colours the customer does not want

        for turn in history + [{"role": "user", "content": message}]:
            text = turn["content"]
            if turn["role"] == "assistant":
                last_reply = text
                continue

            new_max, new_min = find_price_limit(text), find_min_price(text)
            words = "" if BUDGET_PATTERN.match(text) else text
            words, rejected = remove_rejected(words, self.color_pattern)

            for word in rejected:  # also forget it from the earlier topic
                topic = re.sub(rf"\b{re.escape(word.rstrip('s'))}s?\b", " ",
                               topic, flags=re.IGNORECASE)

            # "not shoes, headphones" names a new kind of product: start again
            switched = rejected and self._names_a_type(words)
            continues = rejected or is_follow_up(text, last_reply)

            if topic and continues and not switched:
                if self.color_pattern.search(words):  # new colour replaces old
                    topic = self.color_pattern.sub(" ", topic)
                topic = f"{topic} {words}"
                if new_max is not None or new_min is not None:
                    max_price, min_price = new_max, new_min
            else:  # a new request
                topic, max_price, min_price = words, new_max, new_min
                excluded = set()

            # Remember rejected colours; asking for one again allows it
            rejected_lower = {word.lower() for word in rejected}
            wanted = {color.lower() for color in self.color_pattern.findall(words)}
            excluded -= wanted - rejected_lower
            excluded |= {word for word in rejected_lower
                         if self.color_pattern.fullmatch(word)}

        return topic, max_price, min_price, excluded

    def _search_by_price(self, query, max_price, cheapest, expensive):
        """Collect every match first, then order by price."""
        has_words = meaningful_words(query)

        if has_words:
            found = self.recommender.search(
                query, top_k=len(self.products), max_price=max_price)
            if (cheapest or expensive) and found:
                # Drop weak matches that only share a colour or one small word
                limit = found[0]["similarity_score"] * 0.5
                found = [item for item in found if item["similarity_score"] >= limit]
        else:  # only a price, such as "under 500"
            found = self.products.to_dict("records")
            if max_price is not None:
                found = [item for item in found if item["price"] <= max_price]

        if cheapest or expensive:
            return sorted(found, key=lambda item: item["price"], reverse=bool(expensive))
        if not has_words:
            return sorted(found, key=lambda item: item["price"])
        return found