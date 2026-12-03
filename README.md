# Narrative Gap

Comparative media-coverage intelligence for a B.Tech Data Science project. It retrieves and deduplicates article metadata, stores saved runs in SQLite, and supplies coverage, NLP, clustering, and lexical-tone analysis.

```
cd narrative-gap
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 . Data is stored in `data.db` (SQLite, created on first run).

GDELT requests use one Boolean domain query, a 5.5-second global cooldown, and exponential-backoff retries. Google News RSS is used for old windows or a temporary GDELT failure, with the topic quoted and each outlet constrained by `site:`. Both sources are filtered by whole-word topic keywords before storage, and the analysis dashboards stay scoped to the active search/run. The Article Database provides an explicit all-stored-topics view. The UI can switch, merge, delete, filter, and export saved datasets.

Overview also provides a cached, headline-ranked Wikipedia background brief with alternative article matches and a current-headline snapshot. Short ambiguous queries surface a prominent entity switcher and explain the context used to rank the default match. Unscoped Google News RSS searches use the Indian English locale. Public opinion combines Reddit and Quora RSS with date-bounded indexed web snippets from Instagram, Reddit, and Quora; fetched YouTube titles and available description snippets are included as public context, while Hacker News is queried only for technology topics. Relevant results are scored with VADER and saved in SQLite with their retrieval run. The Sentiment & Tone view translates headline scores into a plain-English narrative split and compares contrasting headlines; Overview also compares average headline wording with public discussion wording. These are lexical-tone comparisons, not measures of truth or bias.
