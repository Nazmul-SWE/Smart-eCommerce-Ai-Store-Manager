"""Read a customer's message: product IDs, prices, follow-ups and "not ..." words."""
import re

from recommender import meaningful_words

#Product IDs
ID_PATTERN = re.compile(r"\bP\d{3}\b", re.IGNORECASE)            # P101
SHORT_ID_PATTERN = re.compile(                                   # "101?" or "id 101"
    r"^\s*(?:(?:product\s*)?(?:id\s*|p\s*)(\d{3})\s*\??|(\d{3})\s*\?)\s*$",
    re.IGNORECASE)

#Prices
# One amount of money: "500", "3,000", "3k", "tk 2000", "2000 taka"
MONEY = r"(?:tk\.?|bdt|taka)?\s*(\d[\d,]*)\s*(k\b)?(?:\s*(?:tk\b|taka\b|bdt\b))?"

# "between 1000 and 3000"
RANGE_PATTERN = re.compile(
    rf"(?:between|from)\s*{MONEY}\s*(?:and|to|-)\s*{MONEY}", re.IGNORECASE)

# "above 5000" (but not "not more than 5000")
MIN_PATTERN = re.compile(
    rf"(?:(?<!not )(?<!no )more than|above|over|at least|starting from)\s*{MONEY}",
    re.IGNORECASE)

# "under 500", "max 2000", "2000 tk"
PRICE_PATTERN = re.compile(
    rf"(?:under|below|less than|not more than|no more than|within|up to|cheaper than|"
    rf"max|budget(?: is| of)?)\s*{MONEY}|\b(\d[\d,]*)\s*(k)?\s*(?:tk|taka|bdt)\b",
    re.IGNORECASE)

# A message that is only a number, such as "5000" or "5k taka"
BUDGET_PATTERN = re.compile(
    r"^\s*(?:tk\.?|bdt|taka)?\s*(\d[\d,]*)\s*(k)?\s*(?:tk|bdt|taka)?\s*[.!]?\s*$",
    re.IGNORECASE)

#Conversation
# Words that point back to the earlier question
FOLLOW_UP_PATTERN = re.compile(
    r"^(what about|how about|and\b)|\b(it|them|those|that one|this one|cheaper)\b",
    re.IGNORECASE)

# Words that start a new question
NEW_REQUEST_PATTERN = re.compile(
    r"^(do|does|is|are|what|which|how|can|show|i need|i want)\b|\byou have\b",
    re.IGNORECASE)

# Words that reject the word after them: "I don't need shoes", "not black"
NEGATION_PATTERN = re.compile(
    r"\b(?:(?:don['’]?t|do not)\s+(?:need|want|like)|not looking for|instead of|"
    r"rather than|except|not(?!\s+(?:have|more|less|only|sure))|"
    r"no(?!\s+(?:more|less|problem)))\s+"
    r"(?!i\b|but\b|need\b|want\b)(?:(?:a|an|any|the)\s+)?([a-z-]+)(\s+shoes?\b)?",
    re.IGNORECASE)


def find_ids(message):
    """Product IDs that the customer asked about, such as ['P101']."""
    short = SHORT_ID_PATTERN.match(message)
    if short:
        number = short.group(1) or short.group(2)
        return ["P" + number]
    return [found.upper() for found in ID_PATTERN.findall(message)]


def to_number(digits, thousands):
    """'3,000' -> 3000, and '3' followed by 'k' -> 3000."""
    number = int(digits.replace(",", ""))
    return number * 1000 if thousands else number


def find_price_limit(text):
    """The highest price wanted, or None."""
    between = RANGE_PATTERN.search(text)
    if between:
        return to_number(between.group(3), between.group(4))

    if MIN_PATTERN.search(text):  # "above 5000" has no upper limit
        return None

    match = BUDGET_PATTERN.match(text) or PRICE_PATTERN.search(text)
    if not match:
        return None
    found = [value for value in match.groups() if value is not None]
    has_k = len(found) > 1
    return to_number(found[0], has_k)


def find_min_price(text):
    """The lowest price wanted, or None."""
    match = RANGE_PATTERN.search(text) or MIN_PATTERN.search(text)
    if not match:
        return None
    return to_number(match.group(1), match.group(2))


def strip_prices(text):
    """Remove price phrases, so that numbers do not affect the text search."""
    for pattern in (RANGE_PATTERN, MIN_PATTERN, PRICE_PATTERN):
        text = pattern.sub(" ", text)
    return text


def is_follow_up(message, last_reply):
    """Does this message only make sense together with the earlier question?"""
    message = message.strip()

    # "what about white?", "5000"
    if FOLLOW_UP_PATTERN.search(message) or BUDGET_PATTERN.match(message):
        return True

    # Only a price, such as "under 500"
    has_price = find_price_limit(message) or find_min_price(message)
    if has_price and not meaningful_words(strip_prices(message)):
        return True

    # An answer to a question that the assistant asked
    assistant_asked = "?" in last_reply[-120:]
    return assistant_asked and not NEW_REQUEST_PATTERN.search(message)


def remove_rejected(text, color_pattern):
    """Return the text without the rejected words, and a list of those words."""
    rejected = []

    def drop(match):
        word, shoes = match.group(1), match.group(2) or ""
        rejected.append(word)
        # In "not black shoes" only the colour is rejected
        if color_pattern.fullmatch(word):
            return shoes
        return " "

    return NEGATION_PATTERN.sub(drop, text), rejected