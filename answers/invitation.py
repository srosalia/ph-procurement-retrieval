"""Conservative second lookup for approved budgets in Section I invitations."""
import re
from decimal import Decimal

from retrieval.corpus import SOURCE_FILES

# Match a single project reference. PDF extraction sometimes pads the hyphens.
IDENTIFIER = r"[A-Z]{2,12}(?:\s*-\s*[A-Z0-9]+){2,8}"
REFERENCE = re.compile(rf"\b{IDENTIFIER}\b", re.I)
QUESTION = re.compile(
    r"(?:what (?:is|was)|show|give me) (?:the )?approved budget"
    r"(?: for the contract)?(?: \(abc\))?(?P<funding> and (?:the )?funding source)?"
    r" for (?:(?P<title>[\w -]+?) (?:in|under) )?PROJECT"
    r"(?: (?:under|in) section (?:i|1)(?: \(invitation to bid\))?(?:,? paragraph 1)?)?[?.]?",
    re.I,
)
INVITATION = re.compile(
    r"^(?:\d+ )?(?:Section I\. )?Invitation to Bid for (?:the )?"
    r"(?P<title>.{1,180}?) 1\. (?P<quote>The [^.]{1,240}?, through the "
    r"(?P<fund>[A-Za-z][A-Za-z &-]{1,100} FY \d{4}) intends to apply the sum of "
    r"(?P<words>[A-Za-z -]{1,180} Pesos) \(Php\s*(?P<amount>\d{1,3}(?:,\d{3})+\.00)\) "
    r"being the ABC to payments under the contract for (?P<project>.{1,180}?) "
    rf"with identification number (?P<id>{IDENTIFIER})\.)", re.I,
)


def compact(text):
    return re.sub(r"\s+", "", text).casefold()


def title_key(text):
    return compact(re.sub(r"\b(?:of|the)\b", "", text, flags=re.I))


def money_words(value):
    """Render whole pesos so conflicting words and figures cannot be silently used."""
    small = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    tens = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()

    def spell(n):
        if n < 20:
            return small[n]
        if n < 100:
            return tens[n // 10] + (" " + small[n % 10] if n % 10 else "")
        for unit, label in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
            if n >= unit:
                return spell(n // unit) + " " + label + (" " + spell(n % unit) if n % unit else "")

    return spell(value) + " pesos"


def lookup(question, pages):
    """Return a draft and its independently retrieved context, or no match."""
    question = " ".join(question.split())
    ids = REFERENCE.findall(question)
    if len(ids) != 1 or not re.search(r"\d", ids[0]):
        return None
    intent = QUESTION.fullmatch(REFERENCE.sub("PROJECT", question))
    if not intent:
        return None
    matches = []
    for page in pages:
        text = " ".join(page.text.split())
        hit = INVITATION.match(text)
        if hit and compact(hit["id"]) == compact(ids[0]):
            matches.append((page, hit))
    if len(matches) != 1:
        return None
    page, hit = matches[0]
    if compact(hit["title"]) != compact(hit["project"]):
        return None
    if intent["title"] and title_key(intent["title"]) != title_key(hit["title"]):
        return None
    amount = Decimal(hit["amount"].replace(",", ""))
    words = " ".join(hit["words"].lower().replace("-", " ").split())
    if not 0 < amount < 10**12 or money_words(int(amount)) != words:
        return None

    # Render from verified fields, never repair a model quote or reuse its figures.
    if intent["funding"]:
        statements = [
            f"The Approved Budget for the Contract is {hit['words']} (Php{hit['amount']}).",
            f"The funding source is the {hit['fund']}.",
        ]
    else:
        statements = [f"The approved budget is Php{hit['amount']}."]
    source = dict(source_id=page.source_id, page=page.page)
    citations = [dict(id=i, **source, quote=hit["quote"],
                      document=f"inputs/corpus/{SOURCE_FILES[page.source_id]}#page={page.page}")
                 for i in range(1, len(statements) + 1)]
    result = dict(status="draft", requires_review=True, method="invitation_lookup", citations=citations,
                  answer=" ".join(f"{s} [{i}]" for i, s in enumerate(statements, 1)))
    return result, dict(passage=1, **source, text=" ".join(page.text.split()))
