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
    evidence: dict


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
            # Cache lexical evidence before layout. Later, restrict the evidence
            # to words compatible with the available crossing letters.
            evidence = {}
            for fan, deck in cards.items():
                for style, hint in enumerate(hints):
                    clue = Clue("", hint, tuple(range(len(word))))
                    scores = guess(clue, deck, {}, scores_only=True)
                    evidence[fan, style] = scores
            entries.append(Entry(word.upper(), article["topic"], source, hints, word in headline,
                                 evidence))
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


def difficulty(entry, style, persona, visible=()):
    scores = entry.evidence[persona, style]
    answer = entry.answer
    support = scores.get(answer, 0)
    if not support:
        return "unseen"
    next_best = max((s for w, s in scores.items()
                     if w != answer and all(w[j] == answer[j] for j in visible)), default=0)
    margin = support - next_best
    support += 0.8 * len(visible)
    if margin < 0:
        return "competing"
    if support + min(1, margin) >= 3.5 and margin > 0:
        return "clear"
    return "uncertain"


def features(entry, style, persona, visible):
    level = difficulty(entry, style, persona, visible)
    return {level: 1, "specific": style, "revealed": int(bool(visible)),
            "reader_" + persona: 1}


class Policy:
    def __init__(self):
        self.weights = Counter()
        self.prior = {"clear": 0.95, "uncertain": 0.5, "competing": 0.3, "unseen": 0.0}
        self.samples = []

    def estimate(self, entry, style, persona, visible):
        values = features(entry, style, persona, visible)
        score = sum(self.weights[key] * value for key, value in values.items())
        return max(0.01, min(0.99, score))

    def update(self, choices, plays):
        old = self.weights.copy()
        for play in plays:
            known = set()
            for attempt in play["attempts"]:
                entry, style, cells = choices[attempt["word"]]
                visible = tuple(i for i, cell in enumerate(cells) if cell in known)
                solved = int(entry.answer == attempt["guess"])
                self.samples.append((features(entry, style, play["persona"], visible), solved))
                if solved:
                    known.update(cells)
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


def forecast(layout, styles, policy, persona):
    # Estimate which letters are likely to be available from straightforward clues.
    known = set()
    total = 0
    waiting = []
    for (entry, cells, _), style in zip(layout, styles):
        if difficulty(entry, style, persona) == "clear":
            known.update(cells)
            total += policy.estimate(entry, style, persona, ())
        else:
            waiting.append((entry, cells, style))
    # A word made clear by the first crossings may unlock a second set.
    pending = []
    unlocked = set()
    for entry, cells, style in waiting:
        visible = tuple(i for i, cell in enumerate(cells) if cell in known)
        if difficulty(entry, style, persona, visible) == "clear":
            unlocked.update(cells)
            total += policy.estimate(entry, style, persona, visible)
        else:
            pending.append((entry, cells, style))
    known.update(unlocked)
    for entry, cells, style in pending:
        visible = tuple(i for i, cell in enumerate(cells) if cell in known)
        total += policy.estimate(entry, style, persona, visible)
    return total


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
            # Discourage clues that look clear to one reader but point to an
            # unrelated competing word for another reader.
            ambiguity = []
            for entry, _, _ in layout:
                costs = []
                for style in (0, 1):
                    levels = {difficulty(entry, style, fan) for fan in LIMITS}
                    costs.append(0.2 if {"clear", "competing"} <= levels else 0)
                ambiguity.append(costs)

            def objective(styles):
                totals = [forecast(layout, styles, policy, fan) for fan in LIMITS]
                penalty = sum(costs[s] for costs, s in zip(ambiguity, styles))
                return quality - sum((n - 5.5) ** 2 for n in totals) + 0.10 * sum(styles) - penalty

            styles = [1] * 8
            value = objective(styles)
            for _ in range(2):
                for i in range(8):
                    trial = styles.copy()
                    trial[i] = 1 - trial[i]
                    score = objective(trial)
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
    for (entry, cells, down), style in zip(layout, styles):
        row, col = cells[0]
        key = str(starts.index(cells[0]) + 1) + ("D" if down else "A")
        for (r, c), letter in zip(cells, entry.answer):
            grid[r][c] = letter
        words.append(dict(id=key, direction="down" if down else "across", row=row + 1,
                          col=col + 1, answer=entry.answer, clue=entry.hints[style],
                          topic=entry.topic, source=entry.source))
        choices[key] = entry, style, cells
    words.sort(key=lambda word: (word["row"], word["col"], word["direction"]))
    return ["".join(row) for row in grid], words, choices

