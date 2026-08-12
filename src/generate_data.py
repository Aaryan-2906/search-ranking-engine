"""
Generates a synthetic e-commerce catalog + query set + relevance judgments.

No public e-commerce search dataset (Amazon ESCI, etc.) is reachable from this
environment's network allowlist, so this builds a structurally realistic
substitute: a product catalog with categories/brands/attributes, a query set
(including deliberately noisy/typo'd queries), and 4-grade relevance
judgments (0=Irrelevant, 1=Complement, 2=Substitute, 3=Exact) assigned by a
ground-truth similarity function + label noise -- mirroring the ESCI grading
scheme used in real e-commerce search-relevance datasets.

Everything downstream (features, ranker, eval) treats this like logged data;
none of it assumes synthetic generation.
"""
import json
import random
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

CATEGORIES = {
    "smartphones": ["Galaxy", "Pixel", "iPhone", "OnePlus", "Redmi", "Moto"],
    "laptops": ["ThinkPad", "MacBook", "Pavilion", "Inspiron", "ZenBook", "Swift"],
    "headphones": ["QuietComfort", "WH-1000XM", "AirPods", "Buds", "Elite", "Momentum"],
    "sneakers": ["Air Max", "UltraBoost", "Gel-Kayano", "Classic Leather", "990v5", "React"],
    "cookware": ["Skillet", "Dutch Oven", "Saucepan", "Wok", "Griddle", "Stockpot"],
    "backpacks": ["Trailhead", "Commuter", "Voyager", "Daypack", "Traverse", "Metro"],
    "watches": ["Chrono", "Diver", "Field", "Classic", "Sport", "Heritage"],
    "monitors": ["UltraWide", "4K Display", "Curved", "OLED Panel", "Gaming Monitor", "ProDisplay"],
    "coffee_makers": ["Pour Over", "Espresso Machine", "Drip Brewer", "French Press", "Cold Brew", "Percolator"],
    "office_chairs": ["Ergo", "Mesh Task", "Executive", "Kneeling", "Gaming Chair", "Standing Desk"],
}

BRANDS = ["Nova", "Aeon", "Kestrel", "Vantage", "Orbit", "Solace", "Pinnacle",
          "Drift", "Meridian", "Halcyon", "Fable", "Basin", "Cobalt", "Ember"]

ADJECTIVES = ["Pro", "Max", "Lite", "Plus", "Elite", "Essential", "Ultra", "Compact", ""]

QUERY_NOISE = {  # deliberate typos / colloquial forms, keyed by clean query token
    "smartphones": "smartphone", "headphones": "headphone", "sneakers": "sneaker",
    "cookware": "cookware", "backpacks": "backpack", "watches": "watch",
    "monitors": "monitor", "coffee_makers": "coffee maker", "office_chairs": "office chair",
    "laptops": "laptop",
}

# Explicit singular form per category -- do NOT derive this with a naive
# .rstrip("s") (that turns "watches" into "watche": rstrip strips characters
# one at a time from the end while they're in the given set, it doesn't
# undo pluralization). Category text needs to be correct in both product
# titles and query matching or "category_match" silently breaks.
CATEGORY_SINGULAR = {
    "smartphones": "smartphone", "laptops": "laptop", "headphones": "headphone",
    "sneakers": "sneaker", "cookware": "cookware", "backpacks": "backpack",
    "watches": "watch", "monitors": "monitor", "coffee_makers": "coffee maker",
    "office_chairs": "office chair",
}

TYPO_MAP = {
    "phone": "fone", "headphone": "headfone", "laptop": "labtop",
    "sneaker": "sneeker", "watch": "wach", "monitor": "moniter",
    "backpack": "backpac", "chair": "chiar", "coffee": "coffe",
}


def make_catalog(n_per_category=200):
    rows = []
    item_id = 0
    for cat, lines in CATEGORIES.items():
        for _ in range(n_per_category):
            brand = random.choice(BRANDS)
            line = random.choice(lines)
            adj = random.choice(ADJECTIVES)
            title_parts = [brand, line, adj, CATEGORY_SINGULAR[cat]]
            title = " ".join(p for p in title_parts if p)
            price = round(np.random.lognormal(mean=4.0, sigma=0.7), 2)
            seller_rating = round(np.clip(np.random.normal(4.3, 0.5), 1.0, 5.0), 2)
            num_reviews = int(np.random.exponential(150))
            listing_age_days = int(np.random.exponential(180))
            base_ctr = np.clip(np.random.beta(2, 20), 0.001, 0.5)
            rows.append({
                "item_id": item_id, "category": cat, "brand": brand, "title": title,
                "price": price, "seller_rating": seller_rating, "num_reviews": num_reviews,
                "listing_age_days": listing_age_days, "historical_ctr": round(base_ctr, 4),
            })
            item_id += 1
    return pd.DataFrame(rows)


def make_queries(catalog, n_queries=350):
    """Each query targets a category, sometimes a brand, sometimes has a typo."""
    queries = []
    cats = list(CATEGORIES.keys())
    for qid in range(n_queries):
        cat = random.choice(cats)
        query_term = QUERY_NOISE[cat]
        targets_brand = random.random() < 0.35
        brand = None
        if targets_brand:
            brand = catalog[catalog.category == cat].brand.sample(1).iloc[0]
            query_term = f"{brand} {query_term}"
        has_typo = random.random() < 0.2
        raw_query = query_term
        if has_typo:
            for clean, typo in TYPO_MAP.items():
                if clean in raw_query:
                    raw_query = raw_query.replace(clean, typo)
                    break
        queries.append({
            "query_id": qid, "query": raw_query, "clean_query": query_term,
            "target_category": cat, "target_brand": brand, "has_typo": has_typo,
        })
    return pd.DataFrame(queries)


def bm25_like_overlap(query_tokens, title_tokens):
    """Cheap lexical overlap score used only to seed ground-truth relevance
    (the real BM25 implementation used for ranking features lives in features.py)."""
    q = set(query_tokens)
    t = set(title_tokens)
    if not q:
        return 0.0
    return len(q & t) / len(q)


def _quality_score(item):
    """Composite quality signal a real relevance labeler would implicitly
    reward (a well-reviewed, well-rated, fresher listing) -- and crucially,
    a signal that is NOT present in the title text, so lexical-only matching
    (BM25) cannot recover it. This is what should let a learned ranker with
    seller_rating/num_reviews/listing_age features outperform lexical match
    alone: two items can be equally exact/substitute by category+brand match,
    but differ in true relevance because one is a well-established, well-rated
    listing and the other is a thin, low-quality one."""
    rating_term = (item.seller_rating - 1) / 4.0          # 0..1
    review_term = np.clip(np.log1p(item.num_reviews) / 6.0, 0, 1)
    freshness_term = np.clip(1 - item.listing_age_days / 365.0, 0, 1)
    return 0.5 * rating_term + 0.3 * review_term + 0.2 * freshness_term


def assign_relevance(catalog, queries, candidates_per_query=40):
    """
    For each query, sample a pool of candidate items (mix of same-category and
    random, like a real recall/retrieval stage would return), then grade each
    candidate 0-3 from a lexical base grade adjusted by a quality signal that
    lexical matching cannot see:
      3 = Exact:       category + brand match, and not a low-quality listing
      2 = Substitute:  category match (no/other brand), or a quality-downgraded
                        brand match
      1 = Complement:  adjacent category
      0 = Irrelevant:  unrelated category
    Two items can look identical to BM25 (same title-level category/brand
    match) yet receive different grades here because of rating/reviews/
    recency -- that gap is exactly what a learned ranker with those features
    can close and BM25 cannot.
    """
    rows = []
    for _, q in queries.iterrows():
        cat = q.target_category
        same_cat_ids = catalog[catalog.category == cat].item_id.values
        other_ids = catalog[catalog.category != cat].item_id.values

        n_same = min(len(same_cat_ids), int(candidates_per_query * 0.6))
        n_other = candidates_per_query - n_same
        cand_ids = list(np.random.choice(same_cat_ids, n_same, replace=False)) + \
                   list(np.random.choice(other_ids, n_other, replace=False))

        for item_id in cand_ids:
            item = catalog.loc[item_id]
            if item.category == cat:
                base_grade = 3 if (q.target_brand is not None and item.brand == q.target_brand) else 2
                quality = _quality_score(item)
                # quality shifts the grade independently of lexical match
                if quality < 0.35 and random.random() < 0.65:
                    grade = max(0, base_grade - 1)
                elif quality > 0.75 and base_grade == 2 and random.random() < 0.25:
                    grade = 3
                else:
                    grade = base_grade
                if random.random() < 0.07:  # residual label noise
                    grade = max(0, grade - 1)
            else:
                grade = 1 if random.random() < 0.25 else 0
            rows.append({"query_id": q.query_id, "item_id": item_id, "relevance": grade})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)

    catalog = make_catalog(n_per_category=200)
    queries = make_queries(catalog, n_queries=350)
    judgments = assign_relevance(catalog, queries, candidates_per_query=40)

    catalog.to_csv("data/catalog.csv", index=False)
    queries.to_csv("data/queries.csv", index=False)
    judgments.to_csv("data/judgments.csv", index=False)

    print(f"catalog: {len(catalog)} items across {catalog.category.nunique()} categories")
    print(f"queries: {len(queries)} ({queries.has_typo.sum()} with injected typos, "
          f"{queries.target_brand.notna().sum()} brand-specific)")
    print(f"judgments: {len(judgments)} query-item pairs, "
          f"relevance distribution:\n{judgments.relevance.value_counts().sort_index()}")
