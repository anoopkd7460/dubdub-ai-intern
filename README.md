# A crossword engine that learns

The creator builds a connected 9×9 news crossword with eight entries. Three fixed players solve the same grid independently. The creator updates its difficulty model from their attempts and uses it on the next day.

## Run the experiment

Use Python 3.10 or later. The bundled experiment only needs the standard library. From the repository root, run:

```powershell
python run.py
python check_puzzle.py final/final-1.json final/final-2.json final/final-3.json
```

The first command runs all five learning rounds, freezes the learned model, then evaluates it on three new days. It also runs the original creator on those same days for comparison. The random seed is the publication date. Use `python run.py --out replay` to keep a separate copy.

| File | Contents |
| --- | --- |
| `final/final-1.json` through `final/final-3.json` | December 29–31, 2026 with all three play traces |
| `improvement_log.json` | Five rounds, scores, attempt counts, clue mix and weight changes |
| `results/round-*.json` | Training puzzles and attempts for December 24–28 |
| `results/baseline-*.json` | Original creator on the three evaluation dates |
| `results/comparison.json` | Paired results for the initial and trained creators |
| `report.pdf` | One-page design and results summary |

## Data and clue writing

The eight compressed snapshots in `news/` contain Guardian headlines, article links, publication dates, topics, body word counts and a WordNet index. The article date comes from the publisher's `article:published_time` in UTC. Each word carries its own source. The snapshots cover 361 stories. The news reader tokenises each full article and keeps its word counts so the experiment can run without network access. The counts preserve vocabulary and frequency while discarding sentence order.

I wrote the reusable two-level definitions in `lexicon.txt` and short subject labels for selected stories before the experiment. The creator looks for a matching word in the day's headline or a repeated word in a labelled article. It uses the label as context, falling back to a masked headline. The generator filters out answer leaks and avoids repeated sources and simple plural variants. Subject labels appear in the public clues. They are excluded from the player’s reading material.

## How the agents work

1. **Creator.** `creator.py` samples connected layouts. A word starts in the centre and each additional word crosses an existing one. The placement rules reject collisions, adjacent parallel runs and merged ends. The search uses at most three words per topic. The original creator prefers specific clues, labelled stories, headline words and crossings.
2. **Player.** `run.py` passes only the clue text, ID and cell positions to `player.py`. Each persona gets all headlines and only the full-article counts for its own topic. The solver ranks candidates by news context, WordNet gloss and synonym overlap, frequency and known letters. It tries the most confident remaining clue and leaves a blank for low confidence. The verifier returns one Boolean. Only a correct guess reveals crossing letters. The sports, entertainment and current affairs players stop after 3, 4 and 6 consecutive misses respectively. Each run starts with an empty board.
3. **Learning.** The creator measures the support for a candidate relative to alternatives of the same length. It reconstructs the letters each player had at the time of each attempt. It classifies the clue as clear, uncertain, competing or unseen under that pattern. A regularised linear model fits the attempted clues with successes coded as 1 and misses as 0. The coefficients capture the effect of clue style, persona and revealed letters. The log records their changes. Unattempted clues are excluded.
4. **Selection.** The creator estimates which letters the clearest clues will reveal, then considers a second set of crossings. Starting with specific clues, it makes two passes over the layout and keeps a change in wording when it improves the score. The objective penalises predicted totals far from 5.5 and clues that favour an unrelated competing answer for another reader. It rewards news context, crossings and specific clues. Every puzzle is checked before it is saved.

The trained creator reached 5–6 solves in all nine final plays. The initial creator reached that range in four. The paired comparison uses the same input, layout seed and fixed player for both versions. The three evaluation dates are excluded from learning. I inspected development runs on these dates while revising the implementation, so the reported scores are a reproducible comparison rather than an independent blind test.

## Refresh for a later submission

The last puzzle should use the day before submission. The bundled dates assume submission on January 1, 2027. To collect eight consecutive days ending yesterday, use PowerShell with a network connection:

```powershell
python -m pip install requests beautifulsoup4 nltk
python -m nltk.downloader wordnet
$last = (Get-Date).Date.AddDays(-1)
$days = 7..0 | ForEach-Object { $last.AddDays(-$_).ToString('yyyy-MM-dd') }
python news.py $days
python run.py --last-day $days[-1] --out replay
python check_puzzle.py replay/final/final-1.json replay/final/final-2.json replay/final/final-3.json
```

Only fetch missing dates when keeping the original snapshots. Fresh archives depend on publisher availability. Their unlabelled stories use masked headlines. Review the new clues and regenerate the results summary if the dates change.

## Sources

News metadata and article vocabulary come from [The Guardian](https://www.theguardian.com/). Individual source links are in each puzzle. The player index uses [Princeton WordNet 3.0](https://wordnet.princeton.edu/) through NLTK. The included checker is the original supplied with the assignment.

