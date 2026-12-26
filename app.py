"""Web UI.  Run: streamlit run app.py"""
# access on localhost:8501
import calendar, html, re
from datetime import timedelta
import altair as alt
import dateparser
import pandas as pd
import streamlit as st
from elasticsearch import Elasticsearch
from geopy.geocoders import Nominatim
from sentence_transformers import SentenceTransformer
from st_keyup import st_keyup

INDEX = "reuters_spatio_temporal"
# ranking weights: tune on a few queries, then keep fixed
W_BM25, W_SEMANTIC, W_TIME, W_PLACE = 0.3, 10, 20, 20   ## these weights have been edited after tuning
TIME_SCALE, PLACE_SCALE = "7d", "500km"
ACCENT = "#C8791A"

st.set_page_config(page_title="Reuters 1987 search", page_icon="🗞️", layout="centered")
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:wght@500;700&family=IBM+Plex+Sans:wght@400;600&display=swap');
html, body, p, input, button, label {{font-family:'IBM Plex Sans',sans-serif}}
h1, h3 {{font-family:'Newsreader',Georgia,serif !important}}
h1 {{border-bottom:4px double {ACCENT}; padding-bottom:.4rem}}
.hit {{border-left:3px solid {ACCENT}; padding:0 0 0 .9rem; margin:1.3rem 0}}
.hit b {{font-family:'Newsreader',Georgia,serif; font-size:1.2rem}}
.hit small {{opacity:.65; display:block}}
</style>""", unsafe_allow_html=True)

es = Elasticsearch("http://localhost:9200", request_timeout=60)

@st.cache_resource
def get_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_data
def find_place(name):
    loc = Nominatim(user_agent="reuters_ir_2026").geocode(name, language="en", timeout=10)
    return {"lat": loc.latitude, "lon": loc.longitude} if loc else None

def parse_time(text):
    """'last week of March 1987' -> (start, end) datetimes."""
    text = text.strip().lower()
    mod = re.match(r"(first week of|last week of|early|mid|late)\s+", text)
    rest = text[mod.end():] if mod else text
    d = dateparser.parse(rest, settings={"PREFER_DAY_OF_MONTH": "first"})
    if d is None:
        return None
    if re.search(r"\b\d{1,2}\b", rest):          # an exact day
        return d, d
    start, end = d.replace(day=1), d.replace(day=calendar.monthrange(d.year, d.month)[1])
    kind = mod.group(1) if mod else ""
    if kind == "last week of":
        start = end - timedelta(days=6)
    elif kind == "first week of":
        end = start + timedelta(days=6)
    elif kind == "early":
        end = start.replace(day=10)
    elif kind == "mid":
        start, end = start.replace(day=11), start.replace(day=20)
    elif kind == "late":
        start = start.replace(day=21)
    return start, end

def understand(when, where):
    period = parse_time(when) if when else None
    point = find_place(where) if where else None
    if when and not period:
        st.warning(f"I couldn’t read the time “{when}”. Try “March 1987”.")
    if where and not point:
        st.warning(f"I couldn’t find the place “{where}”. Check the spelling.")
    return period, point

def autocomplete(prefix):
    res = es.search(index=INDEX, size=10, source=["title"],
                    query={"match": {"title.autocomplete": {
                        "query": prefix, "operator": "and",
                        "fuzziness": "AUTO:4,7", "prefix_length": 1}}},
                    collapse={"field": "title.keyword"})
    return [h["_source"]["title"] for h in res["hits"]["hits"]]

def ranked(text, period, point, semantic, spacetime):
    functions = []
    
    if semantic and text:
        functions.append({"weight": W_SEMANTIC, "script_score": {"script": {
            "source": """
                if (doc['content_vector'].size() == 0) { return 0.0; }
                return (cosineSimilarity(params.v, 'content_vector') + 1.0) / 2;
            """,
            "params": {"v": get_model().encode(text).tolist()}}}})
        
    if spacetime and period:
        start, end = period
        half = (end - start) / 2
        functions.append({"weight": W_TIME, "gauss": {"date": {
            "origin": (start + half).strftime("%Y-%m-%dT%H:%M:%S"),
            "offset": f"{max(half.days, 0)}d", "scale": TIME_SCALE}}})
    if spacetime and point:
        # without the filter, articles with no geopoint would get a full score
        functions.append({"weight": W_PLACE, "filter": {"exists": {"field": "geopoint"}},
                          "gauss": {"geopoint": {"origin": point, "scale": PLACE_SCALE}}})
    words = {"multi_match": {"query": text, "fields": ["title^3", "content"], "boost": W_BM25}}
    if not text:
        base = {"match_all": {"boost": 0}}
    elif semantic:   # every article is scored, even without the exact words
        base = {"bool": {"must": {"match_all": {"boost": 0}}, "should": words}}
    else:
        base = words
    query = {"function_score": {"query": base, "functions": functions,
                                "score_mode": "sum", "boost_mode": "sum"}}
    try:
        return es.search(index=INDEX, size=10, query=query, source_excludes=["content_vector"])["hits"]["hits"]

    except Exception as e:
        st.error(f"Search failed: {str(e)}")

        if hasattr(e, "body"):
            st.json(e.body)

        return []

st.title("Reuters 1987 search")
if not es.ping() or not es.indices.exists(index=INDEX):
    st.error("No index yet. Run `docker compose up -d`, then `python index.py`.")
    st.stop()

tab_search, tab_auto, tab_places, tab_time = st.tabs(
    ["Search", "Title suggestions", "Top places", "Over time"])

with tab_search:
    with st.form("search"):
        text = st.text_input("What", placeholder="oil prices OPEC")
        c1, c2 = st.columns(2)
        when = c1.text_input("When", placeholder="last week of March 1987")
        where = c2.text_input("Where", placeholder="Persian Gulf")
        c3, c4 = st.columns(2)
        semantic = c3.checkbox("Match by meaning", True)
        spacetime = c4.checkbox("Favour nearby and recent", True)
        go = st.form_submit_button("Search", type="primary")
    if go:
        if not (text or when or where):
            st.info("Fill in at least one field.")
        else:
            hits = ranked(text, *understand(when, where), semantic, spacetime)
            if not hits:
                st.info("No articles matched. Try fewer words.")
            for i, h in enumerate(hits, 1):
                s = h["_source"]
                title = html.escape(s.get("title") or "(no title)")
                snippet = html.escape((s.get("content") or "")[:220])
                st.markdown(
                    f"<div class='hit'><b>{i}. {title}</b><small>{s['date'][:10]}, "
                    f"score {h['_score']:.2f}, id {h['_id']}</small>{snippet}</div>",
                    unsafe_allow_html=True)

with tab_auto:
    typed = st_keyup("Start typing a title", debounce=250, key="auto")
    if typed and len(typed.strip()) >= 3:
        titles = autocomplete(typed.strip())
        st.dataframe(pd.DataFrame({"Suggested titles": titles}),
                     hide_index=True, use_container_width=True)
    else:
        st.caption("Suggestions appear from the third character.")

with tab_places:
    res = es.search(index=INDEX, size=0, aggs={"g": {
        "nested": {"path": "georeferences"}, "aggs": {"names": {
            "terms": {"field": "georeferences.text.keyword", "size": 10,
                      "order": {"docs.doc_count": "desc"}},
            "aggs": {"docs": {"reverse_nested": {}},
                     "one": {"top_hits": {"size": 1}}}}}}})
    rows = [{"Place": b["key"], "Articles": b["docs"]["doc_count"],
             **b["one"]["hits"]["hits"][0]["_source"]["location"]}
            for b in res["aggregations"]["g"]["names"]["buckets"]]
    top = pd.DataFrame(rows)
    st.dataframe(top[["Place", "Articles"]], hide_index=True, use_container_width=True)
    st.map(top, latitude="lat", longitude="lon", color=ACCENT, size=200000, zoom=0)

with tab_time:
    c1, c2 = st.columns(2)
    text_t = c1.text_input("What", placeholder="crude oil", key="t_what")
    where_t = c2.text_input("Where (within 1000 km)", placeholder="Persian Gulf", key="t_where")
    when_t = st.text_input("When", placeholder="April 1987", key="t_when")
    period, point = understand(when_t, where_t)
    filters = []
    if text_t:
        filters.append({"multi_match": {"query": text_t, "operator": "and",
                                        "fields": ["title", "content"]}})
    if period:
        filters.append({"range": {"date": {
            "gte": period[0].strftime("%Y-%m-%d"),
            "lte": period[1].strftime("%Y-%m-%d") + "||/d"}}})
    if point:
        filters.append({"geo_distance": {"distance": "1000km", "geopoint": point}})
    res = es.search(index=INDEX, size=0, query={"bool": {"filter": filters}},
                    aggs={"days": {"date_histogram": {
                        "field": "date", "calendar_interval": "1d"}}})
    days = pd.DataFrame([{"Day": b["key_as_string"][:10], "Articles": b["doc_count"]}
                         for b in res["aggregations"]["days"]["buckets"]])
    if days.empty:
        st.info("No articles for this query.")
    else:
        st.altair_chart(alt.Chart(days).mark_bar(color=ACCENT).encode(
            x="Day:T", y="Articles:Q", tooltip=["Day:T", "Articles:Q"]),
            use_container_width=True)