"""Build replayable news indexes from Guardian archive pages."""
import argparse
import gzip
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parent
TOPICS = {"tv-and-radio": "entertainment", "culture": "entertainment",
          "film": "entertainment", "music": "entertainment",
          "sport": "sports", "football": "sports", "world": "current_affairs",
          "business": "current_affairs", "technology": "current_affairs"}


def tokens(text):
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.findall("[a-z]+", ascii_text.lower())


def index(article):
    return dict(title=article["title"], url=article["url"],
                published_date=article["stamp"][:10], topic=TOPICS[article["section"]],
                subject=article.get("subject", ""),
                counts=dict(sorted(Counter(tokens(article["body"])).items())))


def download(day):
    import requests
    from bs4 import BeautifulSoup

    def page(url):
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        return BeautifulSoup(response.content.decode("utf8", "replace"), "html.parser")

    path = day.strftime("%Y/%b/%d").lower()
    jobs = {}
    for section in TOPICS:
        listing = page(f"https://www.theguardian.com/{section}/{path}/all")
        for link in listing.select("a[href]"):
            url = link["href"]
            if url.startswith("https://www.theguardian.com/") and f"/{path}/" in url:
                if "/live/" not in url and link.get_text(strip=True) not in ("Older", "Newer"):
                    jobs.setdefault(url, section)

    def read(url):
        try:
            document = page(url)
            stamp = document.select_one('meta[property="article:published_time"]')
            title = document.select_one('meta[property="og:title"]')
            body = " ".join(p.get_text(" ", strip=True) for p in document.select("article p"))
            if stamp and title and stamp["content"][:10] == day.isoformat() and len(body) >= 400:
                return index(dict(title=title["content"], url=url, body=body,
                                  stamp=stamp["content"], section=jobs[url]))
        except requests.RequestException as exc:
            print(f"Skipped {url} ({exc})")
        return None

    with ThreadPoolExecutor(max_workers=5) as pool:
        return [item for item in pool.map(read, sorted(jobs)) if item]


def associations(articles):
    """Cache a small WordNet lookup for every news token, independently of the creator."""
    from nltk.corpus import wordnet

    vocabulary = set()
    for article in articles:
        vocabulary.update(article["counts"])
        vocabulary.update(tokens(article["title"]))
    lookup = {}
    for word in sorted(vocabulary):
        if not 3 <= len(word) <= 9:
            continue
        senses = wordnet.synsets(word, pos=wordnet.NOUN)[:4]
        if not senses:
            continue
        terms = set()
        for sense in senses:
            terms.update(tokens(sense.definition()))
            for lemma in sense.lemma_names():
                terms.update(tokens(lemma))
            for parent in sense.hypernyms():
                terms.update(tokens(" ".join(parent.lemma_names())))
        lookup[word] = sorted(terms - {word})
    return lookup


def save(day, articles):
    if not articles:
        raise ValueError(f"No usable news for {day}")
    data = {"articles": articles, "associations": associations(articles)}
    encoded = json.dumps(data, ensure_ascii=False).encode("utf8")
    (ROOT / "news" / f"{day}.json.gz").write_bytes(gzip.compress(encoded, mtime=0))
    print(day, len(articles), "articles", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dates", type=date.fromisoformat, nargs="+")
    for day in parser.parse_args().dates:
        save(day, download(day))

