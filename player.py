"""Fixed, stateless solver. The only puzzle input is a set of public clues."""
from collections import Counter
from math import log1p
from typing import NamedTuple

from news import tokens

LIMITS = {"sports_fan": 3, "entertainment_fan": 4, "current_affairs_fan": 6}
STOP = set("the a an of for with in on at to as and or is it by from that this one who".split())


class Clue(NamedTuple):
    id: str
    text: str
    cells: tuple


def reading(articles, associations, interest):
    """Read the whole section of interest. Use headlines elsewhere."""
    cards = []
    for article in articles:
        headline = set(tokens(article["title"]))
        counts = article["counts"] if article["topic"] == interest else {}
        terms = headline | counts.keys()
        context = headline - STOP
        if counts:
            context |= set(counts)
        candidates = {}
        for token in terms - STOP:
            if 3 <= len(token) <= 9:
                meaning = set(associations.get(token, ())) - STOP
                familiarity = 0.75 * (token in headline) + 0.4 * log1p(counts.get(token, 0))
                candidates[token.upper()] = (meaning, familiarity)
        cards.append((context, candidates))
    return cards


def guess(clue, cards, letters, scores_only=False):
    # Parentheses identify the news subject. The rest is the definition.
    definition, _, subject = clue.text.partition(" (")
    hint = set(tokens(definition)) - STOP
    anchor = set(tokens(subject)) - STOP
    known = {i: letters[cell] for i, cell in enumerate(clue.cells) if cell in letters}
    scores = {}
    for context, candidates in cards:
        overlap = len(context & anchor)
        if not overlap:
            continue
        for word, (meaning, familiarity) in candidates.items():
            if len(word) != len(clue.cells) or any(word[i] != v for i, v in known.items()):
                continue
            score = (1.6 * overlap / len(anchor) + familiarity
                     + 1.5 * len(meaning & hint) + 0.8 * len(known))
            scores[word] = max(scores.get(word, 0), score)
    if scores_only:
        return scores
    if not scores:
        return "", 0.0
    ranked = sorted(scores, key=lambda word: (-scores[word], word))
    top = scores[ranked[0]]
    margin = top - (scores[ranked[1]] if len(ranked) > 1 else 0)
    confidence = top + min(1, margin)
    return (ranked[0] if confidence >= 3.5 else ""), confidence


def play(clues, articles, associations, persona, verify):
    interest = persona.removesuffix("_fan")
    cards = reading(articles, associations, interest)
    pending = list(clues)
    attempts, letters = [], {}
    misses = solved = 0
    while pending and misses < LIMITS[persona]:
        options = [(clue, *guess(clue, cards, letters)) for clue in pending]
        clue, answer, _ = max(options, key=lambda option: option[2])
        pending.remove(clue)
        attempts.append({"word": clue.id, "guess": answer})
        if verify(clue.id, answer):
            letters.update(zip(clue.cells, answer))
            misses = 0
            solved += 1
        else:
            misses += 1
    return dict(persona=persona, attempts=attempts, words_solved=solved,
                gave_up=misses == LIMITS[persona])

