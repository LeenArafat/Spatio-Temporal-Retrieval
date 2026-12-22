"""search_core.py - the search pipeline of Task 5b (query analyzer + four-signal ranking).
Shared by evaluation.ipynb (Task 6) and the web app (app.py), so the code lives in one place.
Needs: Elasticsearch running with the index, ir_project_output/geocode_cache.json and
normalize_temporal_expressions.py in the same folder."""

import os
import re
import json
import pandas as pd
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer

OUTPUT_DIR = "ir_project_output"
CACHE_PATH = os.path.join(OUTPUT_DIR, "geocode_cache.json")
INDEX_NAME = "reuters_spatio_temporal"

es = Elasticsearch("http://localhost:9200")
model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_query(text):
    return model.encode(text, normalize_embeddings=True).tolist()

def load_cache(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_cache(cache, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

geocode_cache = load_cache(CACHE_PATH)

_geocoder = None   # created only when a new (uncached) query is really needed

def geocode_new(query):
    """Ask Nominatim for one place (rate limited). Returns {'lat','lon'} or None."""
    global _geocoder
    if _geocoder is None:
        from geopy.geocoders import Nominatim
        from geopy.extra.rate_limiter import RateLimiter
        nominatim = Nominatim(user_agent="reuters_spatiotemporal_ir_2026")
        _geocoder = RateLimiter(nominatim.geocode, min_delay_seconds=1.1,
                                error_wait_seconds=3.0, max_retries=2, swallow_exceptions=True)
    loc = _geocoder(query, language="en", timeout=10)
    if loc is None:
        return None
    return {"lat": round(float(loc.latitude), 6), "lon": round(float(loc.longitude), 6)}

import calendar
from normalize_temporal_expressions import normalize_temporal_expressions


# Reference date for queries without a year (e.g. "April"): the end of the collection (20 Oct 1987),
# so dateparser's PREFER_DATES_FROM="past" resolves to 1987.
QUERY_REF_DATE = pd.Timestamp("1987-10-20")
DEFAULT_YEAR = 1987

MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name}) # abbr: abbreviation, e.g. Jan, Feb ...

WEEK_WORDS = {"first": (1, 7), "second": (8, 14), "third": (15, 21), "fourth": (22, 28), "last": None}
PART_WORDS = {"early": (1, 10), "mid": (11, 20), "late": (21, None)}   # None = last day of the month

def make_range(start_day, end_day, year, month, label):
    """Build a time range dict from day numbers inside one month."""
    last_day = calendar.monthrange(year, month)[1]
    end_day = last_day if end_day is None else min(end_day, last_day)
    start = pd.Timestamp(year, month, start_day)
    end = pd.Timestamp(year, month, end_day, 23, 59, 59)
    return {"start": start, "end": end, "center": start + (end - start) / 2, "label": label}

def parse_query_time(expr):
    """Turn a temporal expression into a date range {start, end, center}. Returns None if empty/unknown."""
    if not expr or not expr.strip():
        return None
    text = expr.strip().lower()

    # Pattern 1: "last week of March 1987", "first week of April"
    m = re.fullmatch(r"(?:the\s+)?(first|second|third|fourth|last)\s+week\s+of\s+([a-z]+)(?:\s+(\d{4}))?", text)
    if m and m.group(2) in MONTHS:
        month, year = MONTHS[m.group(2)], int(m.group(3) or DEFAULT_YEAR)
        if m.group(1) == "last":
            last_day = calendar.monthrange(year, month)[1]
            return make_range(last_day - 6, last_day, year, month, expr)
        start_day, end_day = WEEK_WORDS[m.group(1)]
        return make_range(start_day, end_day, year, month, expr)

    # Pattern 2: "early / mid / late March 1987"
    m = re.fullmatch(r"(early|mid|late)\s+([a-z]+)(?:\s+(\d{4}))?", text)
    if m and m.group(2) in MONTHS:
        month, year = MONTHS[m.group(2)], int(m.group(3) or DEFAULT_YEAR)
        start_day, end_day = PART_WORDS[m.group(1)]
        return make_range(start_day, end_day, year, month, expr)

    # Everything else: reuse the Task 2 normalizer so queries and documents are normalized in the same way.
    results = normalize_temporal_expressions([expr.strip()], QUERY_REF_DATE)
    if not results:
        return None
    value = results[0]["value"]                      # 'YYYY', 'YYYY-MM' or 'YYYY-MM-DD'
    parts = [int(p) for p in value.split("-")]
    if len(parts) == 1:                              # whole year
        start, end = pd.Timestamp(parts[0], 1, 1), pd.Timestamp(parts[0], 12, 31, 23, 59, 59)
    elif len(parts) == 2:                            # whole month
        return make_range(1, None, parts[0], parts[1], expr)
    else:                                            # one day
        start, end = pd.Timestamp(*parts), pd.Timestamp(*parts, 23, 59, 59)
    return {"start": start, "end": end, "center": start + (end - start) / 2, "label": expr}

# Places that Nominatim may not return as a clean point (seas, gulfs). Approximate centre, checked manually.
MANUAL_PLACES = {
    "persian gulf": {"lat": 27.0, "lon": 51.5},
}

def geocode_query_place(name):
    """Return {'lat','lon'} for a query place, using the same cache as the documents (Task 2/4)."""
    if not name or not name.strip():
        return None
    name = name.strip()
    if name.lower() in MANUAL_PLACES:
        return MANUAL_PLACES[name.lower()]
    if name not in geocode_cache:                    # only call Nominatim for new names
        geocode_cache[name] = geocode_new(name)
        save_cache(geocode_cache, CACHE_PATH)
    return geocode_cache[name]

def analyze_query(text="", time_expr="", place=""):
    """Query analyzer: (text, temporal expression, georeference) -> structured query."""
    return {
        "text": (text or "").strip(),
        "time": parse_query_time(time_expr),
        "location": geocode_query_place(place),
        "place_name": (place or "").strip(),
    }

# Final weights: set W2, chosen on the training queries in Step 4a.
# BM25 scores are unbounded (often 5-30), while cosine and decay scores are between 0 and 1,
# so the other weights must be larger than the BM25 weight to matter.
DEFAULT_WEIGHTS = {"bm25": 0.3, "semantic": 10.0, "recency": 15.0, "localization": 15.0}

TIME_SCALE = "7d"        # score drops to 0.5 at 7 days outside the query range
GEO_SCALE = "1500km"     # score drops to 0.5 at 1500 km from the query location (Step 4a conclusion)

def build_search_query(analyzed, weights=DEFAULT_WEIGHTS, k=100):
    """Build one Elasticsearch query that adds the four signals:
    score = w_bm25*BM25 + w_sem*cosine + w_rec*time_decay + w_loc*geo_decay
    A signal is left out if its weight is 0 or the matching part of the query is empty."""
    text = analyzed["text"]

    # --- Signals 1 and 2: the text part (inside a bool/should, scores are added) ---
    should = []
    if text and weights.get("bm25", 0) > 0:
        should.append({
            "multi_match": {
                "query": text,
                "fields": ["title^3", "content"],        # title counts three times more
                "boost": weights["bm25"],
            }
        })
    if text and weights.get("semantic", 0) > 0:
        should.append({
            "knn": {
                "field": "content_vector",
                "query_vector": embed_query(text),
                "k": k,
                "num_candidates": 2 * k,
                "boost": weights["semantic"],
            }
        })
    base_query = {"bool": {"should": should, "minimum_should_match": 1}} if should else {"match_all": {}}

    # --- Signals 3 and 4: Gaussian decay functions (each one is added to the score) ---
    functions = []
    t = analyzed["time"]
    if t and weights.get("recency", 0) > 0:
        half_width_days = max(0, int(((t["end"] - t["start"]) / 2).days))
        functions.append({
            "filter": {"exists": {"field": "date"}},
            "gauss": {"date": {
                "origin": t["center"].strftime("%Y-%m-%dT%H:%M:%S"),
                "offset": f"{half_width_days}d",         # anything inside the range gets the full score
                "scale": TIME_SCALE,
                "decay": 0.5,
            }},
            "weight": weights["recency"],
        })
    loc = analyzed["location"]
    if loc and weights.get("localization", 0) > 0:
        functions.append({
            # articles without a geopoint get NO spatial bonus (a missing field would otherwise score 1)
            "filter": {"exists": {"field": "geopoint"}},
            "gauss": {"geopoint": {
                "origin": {"lat": loc["lat"], "lon": loc["lon"]},
                "offset": "0km",
                "scale": GEO_SCALE,
                "decay": 0.5,
            }},
            "weight": weights["localization"],
        })

    if not functions:
        return base_query
    return {"function_score": {"query": base_query, "functions": functions,
                               "score_mode": "sum", "boost_mode": "sum"}}

def search_articles(text="", time_expr="", place="", weights=DEFAULT_WEIGHTS, size=10):
    """Full pipeline: analyze the query tuple, build the query, run it, return a DataFrame."""
    analyzed = analyze_query(text, time_expr, place)
    query = build_search_query(analyzed, weights)
    response = es.search(index=INDEX_NAME, query=query, size=size,
                         source=["title", "date", "places", "geopoint_source"])
    rows = [{
        "id": h["_id"],
        "score": round(h["_score"], 3),
        "date": h["_source"].get("date", "")[:10],
        "title": h["_source"].get("title", "(no title)"),
        "places": ",".join(h["_source"].get("places", [])),
    } for h in response["hits"]["hits"]]
    return pd.DataFrame(rows, index=range(1, len(rows) + 1))

# The four system variants of the Task 6 evaluation (D = final system). B, C and D share the same weights as W2.
VARIANTS = {
    "A": {"bm25": 1.0, "semantic": 0.0,  "recency": 0.0,  "localization": 0.0},    # BM25 only
    "B": {"bm25": 0.3, "semantic": 10.0, "recency": 0.0,  "localization": 0.0},    # BM25 + semantic
    "C": {"bm25": 0.3, "semantic": 0.0,  "recency": 15.0, "localization": 15.0},   # BM25 + recency + localization
    "D": DEFAULT_WEIGHTS,                                                          # all four signals
}