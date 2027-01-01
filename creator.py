"""News vocabulary, connected grid search and feedback-driven clue selection."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from random import Random
import re

from news import ROOT, tokens
from player import LIMITS, Clue, reading, guess

TOPICS = tuple(persona.removesuffix("_fan") for persona in LIMITS)


@dataclass(frozen=True)
class Entry:
    answer: str
    topic: str
    source: dict
    hints: tuple
    headline: bool
    difficulty: dict


def candidates(articles, associations):
    lexicon = {topic: {} for topic in TOPICS}
    for line in (ROOT / "lexicon.txt").read_text(encoding="utf8").splitlines():
        if line.startswith("["):
            topic = line.strip("[]")
        elif line and not line.startswith("#"):
            word, *hints = line.split("|")
            lexicon[topic][word] = hints
    cards = {fan: reading(articles, associations, fan.removesuffix("_fan")) for fan in LIMITS}
    entries = []
    for article in articles:
        title = article["title"]
        if " | " in title or "obituary" in title.lower():
            continue
        headline = set(tokens(title))
        source = {key: article[key] for key in ("url", "published_date", "title")}
        vocabulary = lexicon[article["topic"]]
        for word in sorted(vocabulary.keys() & (headline | article["counts"].keys())):
            if word in {"boxing", "series", "test", "court", "pop", "club", "dance", "goal",
                        "tax", "oil", "seed", "minister", "sales", "prices", "match"} and word not in headline:
                continue
            if word not in headline and (article["counts"][word] < 3 or not article["subject"]):
                continue
            subject = article["subject"] or re.sub(rf"\b{word}\b", "___", title, flags=re.I)
            hints = tuple(f"{hint} ({subject})" for hint in vocabulary[word])
            if any(word in re.sub("[^a-z]", "", hint.lower()) for hint in hints):
                continue
            # Use an isolated, empty pattern to measure ambiguity before layout.
            # No attempts, answer checks or simulated plays happen in this stage.
            difficulty = {}
            for fan, deck in cards.items():
                for style, hint in enumerate(hints):
                    clue = Clue("", hint, tuple(range(len(word))))
                    scores = guess(clue, deck, {}, scores_only=True)
                    own = scores.get(word.upper(), 0)
                    next_best = max((s for w, s in scores.items() if w != word.upper()), default=0)
                    difficulty[fan, style] = (own, own - next_best)
            entries.append(Entry(word.upper(), article["topic"], source, hints, word in headline,
                                 difficulty))
    return entries


@lru_cache(maxsize=None)
def path(row, col, down, length):
    return tuple((row + i * down, col + i * (1 - down)) for i in range(length))


def placements(board, entry):
    """Cross at a shared letter. Reject touching parallel runs and merged ends."""
    answer = entry.answer
    for (r, c), (letter, direction) in board.items():
        if direction == 2:
            continue
        down = 1 - direction
        for index, ch in enumerate(answer):
            if ch != letter:
                continue
            row, col = r - index * down, c - index * (1 - down)
            end_r, end_c = row + len(answer) * down, col + len(answer) * (1 - down)
            if min(row, col) < 0 or max(end_r - down, end_c - (1 - down)) >= 9:
                continue
            if (row - down, col - (1 - down)) in board or (end_r, end_c) in board:
                continue
            cells = path(row, col, down, len(answer))
            for (y, x), char in zip(cells, answer):
                if (y, x) in board:
                    if board[y, x] != (char, direction):
                        break
                elif (y + 1 - down, x + down) in board or (y - 1 + down, x - down) in board:
                    break
            else:
                yield cells, down


def layouts(entries, seed, count):
    rng = Random(seed)
    # Each search starts afresh. Prefer headline words and a mix of interests.
    weights = [1 + 3 * e.headline + 2 * ("___" not in e.hints[0]) for e in entries]
    if not entries:
        raise ValueError("No suitable news vocabulary for this date.")
    for _ in range(count * 3):
        if count == 0:
            return
        first = rng.choices(entries, weights)[0]
        down = rng.randrange(2)
        start = (9 - len(first.answer)) // 2
        cells = path(4 if not down else start, 4 if down else start, down, len(first.answer))
        selected = [(first, cells, down)]
        board = {cell: (letter, down) for cell, letter in zip(cells, first.answer)}
        used = {first.answer.rstrip("s")}
        urls = {first.source["url"]}
        topics = Counter([first.topic])
        while len(selected) < 8:
            options = []
            for index in dict.fromkeys(rng.choices(range(len(entries)), weights, k=65)):
                entry = entries[index]
                if (entry.answer.rstrip("s") in used or entry.source["url"] in urls
                        or topics[entry.topic] >= 3):
                    continue
                for cells, down in placements(board, entry):
                    crosses = sum(cell in board for cell in cells)
                    value = (rng.random() * 4 + 1.2 * crosses + 0.8 * entry.headline
                             + 0.8 * ("___" not in entry.hints[0]) - topics[entry.topic])
                    options.append((value, entry, cells, down))
            if not options:
                break
            _, entry, cells, down = max(options, key=lambda item: item[0])
            selected.append((entry, cells, down))
            for cell, letter in zip(cells, entry.answer):
                board[cell] = (letter, 2 if cell in board else down)
            used.add(entry.answer.rstrip("s"))
            urls.add(entry.source["url"])
            topics[entry.topic] += 1
        if len(selected) == 8:
            yield selected
            count -= 1


def features(entry, style, persona, crossings):
    interest = persona.removesuffix("_fan")
    support, margin = entry.difficulty[persona, style]
    if support == 0:
        level = "unseen"
    elif margin < 0:
        level = "competing"
    elif support + min(1, margin) >= 3.5 and margin > 0:
        level = "clear"
    else:
        level = "uncertain"
    return {level: 1, "specific": style, "crossings": crossings - 2,
            "interest": int(entry.topic == interest), "length": (len(entry.answer) - 5) / 3,
            "reader_" + interest: 1}


class Policy:
    def __init__(self):
        self.weights = Counter()
        self.prior = {"clear": 0.95, "uncertain": 0.5, "competing": 0.3, "unseen": 0.0}
        self.samples = []

    def estimate(self, entry, style, persona, crossings):
        values = features(entry, style, persona, crossings)
        score = sum(self.weights[key] * value for key, value in values.items())
        return max(0.01, min(0.99, score))

    def update(self, choices, plays):
        old = self.weights.copy()
        for play in plays:
            for attempt in play["attempts"]:
                entry, style, crossings = choices[attempt["word"]]
                solved = int(entry.answer == attempt["guess"])
                self.samples.append((features(entry, style, play["persona"], crossings), solved))
        # Regularised least squares, coordinate descent on all observations so far.
        keys = sorted({key for values, _ in self.samples for key in values})
        for _ in range(35):
            for key in keys:
                numerator, denominator = 4 * self.prior.get(key, 0), 4
                for values, solved in self.samples:
                    x = values.get(key, 0)
                    if x:
                        rest = sum(self.weights[k] * v for k, v in values.items() if k != key)
                        numerator += x * (solved - rest)
                        denominator += x * x
                self.weights[key] = numerator / denominator
        return {key: round(self.weights[key] - old[key], 4) for key in keys}


def choose(entries, seed, policy):
    best = None
    for layout in layouts(entries, seed, 64):
        occupied = Counter(cell for _, cells, _ in layout for cell in cells)
        crossings = sum(n == 2 for n in occupied.values())
        labelled = sum("___" not in entry.hints[0] for entry, _, _ in layout)
        quality = 0.1 * crossings + 0.45 * labelled + 0.12 * sum(entry.headline for entry, _, _ in layout)
        if not policy.samples:
            # Initial creator favours informative clues, without performance data.
            value = quality
            styles = [1] * 8
        else:
            predictions = [[tuple(policy.estimate(entry, style, fan, sum(occupied[c] == 2 for c in cells))
                                  for fan in LIMITS) for style in (0, 1)] for entry, cells, _ in layout]
            value = float("-inf")
            for mask in range(256):
                trial = [(mask >> i) & 1 for i in range(8)]
                totals = [sum(row[style][p] for row, style in zip(predictions, trial))
                          for p in range(3)]
                score = quality - sum((n - 5.5) ** 2 for n in totals) + 0.10 * sum(trial)
                if score > value:
                    value, styles = score, trial
        if best is None or value > best[0]:
            best = value, layout, styles
    if best is None:
        raise ValueError("Insufficient connected words across topics. Add more news.")
    return best[1:]


def build(entries, seed, policy):
    layout, styles = choose(entries, seed, policy)
    starts = sorted({cells[0] for _, cells, _ in layout})
    grid = [["#"] * 9 for _ in range(9)]
    words, choices = [], {}
    occupied = Counter(cell for _, cells, _ in layout for cell in cells)
    for (entry, cells, down), style in zip(layout, styles):
        row, col = cells[0]
        key = str(starts.index(cells[0]) + 1) + ("D" if down else "A")
        for (r, c), letter in zip(cells, entry.answer):
            grid[r][c] = letter
        words.append(dict(id=key, direction="down" if down else "across", row=row + 1,
                          col=col + 1, answer=entry.answer, clue=entry.hints[style],
                          topic=entry.topic, source=entry.source))
        choices[key] = entry, style, sum(occupied[cell] == 2 for cell in cells)
    words.sort(key=lambda word: (word["row"], word["col"], word["direction"]))
    return ["".join(row) for row in grid], words, choices

