"""Run five consecutive learning rounds and evaluate on three unseen days."""
import argparse
import gzip
from datetime import date, timedelta
import json
from pathlib import Path

from check_puzzle import check
from creator import Policy, build, candidates, path
from news import ROOT, tokens
from player import Clue, LIMITS, play


def read(day):
    snapshot = ROOT / "news" / f"{day}.json.gz"
    data = json.loads(gzip.decompress(snapshot.read_bytes()))
    if any(article["published_date"] != day for article in data["articles"]):
        raise ValueError("Mixed publication dates")
    return data


def simulate(day, name, policy, data):
    articles = data["articles"]
    grid, words, choices = build(candidates(articles, data["associations"]), int(day.replace("-", "")), policy)
    clues = [Clue(w["id"], w["clue"], path(w["row"] - 1, w["col"] - 1,
                    int(w["direction"] == "down"), len(w["answer"]))) for w in words]
    answers = {word["id"]: word["answer"] for word in words}

    def verify(key, guess):
        return answers[key] == guess

    plays = []
    for persona in LIMITS:
        topic = persona.removesuffix("_fan")
        visible = [{"subject": a["subject"], "title": a["title"], "topic": a["topic"],
                    "counts": a["counts"] if a["topic"] == topic else {}} for a in articles]
        vocabulary = {token for a in visible for token in tokens(a["title"])}
        for a in visible:
            vocabulary.update(a["counts"])
        hints = {k: v for k, v in data["associations"].items() if k in vocabulary}
        plays.append(play(clues, visible, hints, persona, verify))
    puzzle = dict(puzzle_id=name, news_date=day, grid=grid, words=words, plays=plays)
    errors = check(puzzle)
    if errors:
        raise ValueError(errors)
    return puzzle, choices


def scores(puzzle):
    return {play["persona"]: play["words_solved"] for play in puzzle["plays"]}


def save(file, data):
    file.parent.mkdir(exist_ok=True, parents=True)
    file.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--last-day", type=date.fromisoformat, default=date(2026, 12, 31))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    days = [(args.last_day - timedelta(days=n)).isoformat() for n in range(7, -1, -1)]
    policy = Policy()
    log = []
    for i, day in enumerate(days[:5], 1):
        name = f"round-{i}"
        puzzle, choices = simulate(day, name, policy, read(day))
        save(args.out / "results" / (name + ".json"), puzzle)
        changes = policy.update(choices, puzzle["plays"])
        log.append(dict(round=i, date=day, scores=scores(puzzle),
                        specific_clues=sum(style for entry, style, crossings in choices.values()),
                        attempts=len(policy.samples), weight_changes=changes,
                        weights={k: round(v, 4) for k, v in policy.weights.items()}))
        print(name, day, scores(puzzle), flush=True)
    save(args.out / "improvement_log.json", log)

    comparison = []
    for i, day in enumerate(days[5:], 1):
        name = f"final-{i}"
        data = read(day)
        puzzle, choices = simulate(day, name, policy, data)
        save(args.out / "final" / (name + ".json"), puzzle)
        baseline, _ = simulate(day, "baseline-" + str(i), Policy(), data)
        save(args.out / "results" / (baseline["puzzle_id"] + ".json"), baseline)
        comparison.append(dict(date=day, initial=scores(baseline), trained=scores(puzzle)))
        print(name, day, scores(baseline), "->", scores(puzzle), flush=True)
    save(args.out / "results" / "comparison.json", comparison)


if __name__ == "__main__":
    main()

