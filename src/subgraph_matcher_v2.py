"""
V2 Subgraph Matcher — Semantic search + KG precision refinement.

Architecture (paper-aligned):
1. Semantic similarity selects candidate articles (top 40)
2. KG keyphrase matching re-ranks within candidates
3. Algorithm 2 edge matching provides final precision boost

This hybrid approach compensates for our KG sparsity (6.7 E1/article)
while maintaining the paper's ontology-guided retrieval philosophy.
"""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openai import OpenAI

from src.config import settings

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

client = OpenAI(api_key=settings.openai_api_key)

ABBREVIATION_MAP = {
    "nlđ": ["người lao động", "lao động"],
    "nsdlđ": ["người sử dụng lao động", "sử dụng lao động"],
    "hđlđ": ["hợp đồng lao động", "hợp đồng"],
    "bhxh": ["bảo hiểm xã hội"],
    "bhyt": ["bảo hiểm y tế"],
}


def load_kg():
    """Load optimized KG and synonym dict."""
    kg_path = DATA_DIR / "kg_optimized_v2.json"
    with open(kg_path, "r", encoding="utf-8") as f:
        edges = json.load(f)
    synonym_path = DATA_DIR / "synonym_dict.json"
    synonym_dict = {}
    if synonym_path.exists():
        with open(synonym_path, "r", encoding="utf-8") as f:
            synonym_dict = json.load(f)
    return edges, synonym_dict


def get_embeddings(texts: list[str], batch_size: int = 1000) -> np.ndarray:
    if not texts:
        return np.array([])
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = client.embeddings.create(model=settings.embedding_model, input=batch)
        all_embs.extend([r.embedding for r in resp.data])
    return np.array(all_embs)


def get_kg_embeddings(kg_edges: list[dict]) -> np.ndarray:
    cache_path = DATA_DIR / "_kg_embeddings_v2.npy"
    if cache_path.exists():
        embs = np.load(str(cache_path))
        if embs.shape[0] == len(kg_edges):
            return embs
    kg_texts = [f"{e['subject']} {e['relation']} {e['object']}" for e in kg_edges]
    print(f"  Computing KG embeddings for {len(kg_texts)} edges...")
    embs = get_embeddings(kg_texts)
    np.save(str(cache_path), embs)
    return embs


def parse_sources(source_str: str) -> set[str]:
    results = set()
    for s in source_str.split(";"):
        match = re.search(r"Điều\s+(\d+)", s.strip())
        if match:
            results.add(f"Điều {match.group(1)}")
    return results


def expand_synonyms(term: str, synonym_dict: dict) -> set[str]:
    synonyms = {term}
    if term in ABBREVIATION_MAP:
        synonyms.update(ABBREVIATION_MAP[term])
    for abbr, expansions in ABBREVIATION_MAP.items():
        if term in expansions:
            synonyms.add(abbr)
            synonyms.update(expansions)
    for key, values in synonym_dict.items():
        key_lower = key.lower()
        values_lower = [v.lower() for v in values]
        if key_lower == term or term in values_lower:
            synonyms.add(key_lower)
            synonyms.update(values_lower)
    return synonyms


def load_article_embeddings():
    emb_path = DATA_DIR / "_article_embeddings_v2.npy"
    ids_path = DATA_DIR / "_article_ids_v2.json"
    if not emb_path.exists() or not ids_path.exists():
        return None, []
    return np.load(str(emb_path)), json.load(open(ids_path, encoding="utf-8"))


def match_subgraph_v2(query_result: dict, stars: list[dict], kg_edges: list[dict],
                      synonym_dict: dict, top_k: int = 20,
                      kg_embeddings: np.ndarray = None) -> list[str]:
    """
    Two-phase retrieval:
    Phase A: Semantic search → select top 40 candidates
    Phase B: KG-based re-ranking within candidates
    """
    all_keyphrases = query_result.get("keyphrases", [])
    focus = query_result.get("focus_entity", "")
    original_question = query_result.get("original_question", " ".join(all_keyphrases))

    # === Phase A: Semantic similarity → candidate selection ===
    article_embs, article_ids = load_article_embeddings()
    semantic_scores = {}

    if article_embs is not None and original_question:
        q_emb = get_embeddings([original_question])
        if q_emb.size > 0:
            q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-10)
            a_norms = np.linalg.norm(article_embs, axis=1, keepdims=True)
            a_norms[a_norms == 0] = 1
            a_normalized = article_embs / a_norms
            similarities = (q_norm @ a_normalized.T).flatten()

            for idx in range(len(article_ids)):
                semantic_scores[article_ids[idx]] = float(similarities[idx])

    # Select top 40 candidates by semantic similarity
    candidates = sorted(semantic_scores.keys(), key=lambda x: semantic_scores.get(x, 0), reverse=True)[:40]
    candidate_set = set(candidates)

    # === Phase B: KG-based re-ranking ===
    # Build keyphrase → articles index
    kp_to_articles = defaultdict(set)
    for edge in kg_edges:
        sources = parse_sources(edge.get("source", ""))
        kp_to_articles[edge["subject"]].update(sources)
        kp_to_articles[edge["object"]].update(sources)

    # Expand query terms with synonyms
    all_query_terms = set()
    for kp in all_keyphrases + ([focus] if focus else []):
        kp_lower = kp.lower().strip()
        if kp_lower and len(kp_lower) >= 2:
            all_query_terms.add(kp_lower)
            all_query_terms.update(expand_synonyms(kp_lower, synonym_dict))

    # KG keyphrase matching scores (only for candidates)
    kg_scores = Counter()
    for term in all_query_terms:
        if len(term) < 2:
            continue
        if term in kp_to_articles:
            matching_arts = kp_to_articles[term] & candidate_set
            n_total = len(kp_to_articles[term])
            idf = math.log(220 / (1 + n_total)) + 1.0
            for art in matching_arts:
                kg_scores[art] += idf

        if len(term) >= 5:
            for kg_kp, arts in kp_to_articles.items():
                if kg_kp != term and len(kg_kp) >= 4:
                    if term in kg_kp or kg_kp in term:
                        matching_arts = arts & candidate_set
                        idf = math.log(220 / (1 + len(arts))) + 1.0
                        for art in matching_arts:
                            kg_scores[art] += idf * 0.5

    # Edge-level matching (Algorithm 2)
    edge_scores = Counter()
    for star in stars:
        for query_edge in star.get("edges", []):
            q_subj = query_edge.get("subject", "").lower().strip()
            q_obj = query_edge.get("object", "").lower().strip()
            q_rel = query_edge.get("relation", "")

            if not q_subj and not q_obj:
                continue

            q_subj_syns = expand_synonyms(q_subj, synonym_dict) if q_subj and q_subj != "?" else set()
            q_obj_syns = expand_synonyms(q_obj, synonym_dict) if q_obj and q_obj != "?" else set()

            for edge in kg_edges:
                sources = parse_sources(edge.get("source", ""))
                matching_sources = sources & candidate_set
                if not matching_sources:
                    continue

                e_subj = edge["subject"]
                e_obj = edge["object"]
                e_rel = edge["relation"]

                subj_match = (not q_subj or q_subj == "?" or
                              e_subj in q_subj_syns or
                              any(s in e_subj for s in q_subj_syns if len(s) >= 3))
                obj_match = (not q_obj or q_obj == "?" or
                             e_obj in q_obj_syns or
                             any(s in e_obj for s in q_obj_syns if len(s) >= 3))
                rel_match = (not q_rel or e_rel == q_rel)

                if subj_match and obj_match and rel_match:
                    for art in matching_sources:
                        edge_scores[art] += 3
                elif (subj_match or obj_match) and rel_match:
                    for art in matching_sources:
                        edge_scores[art] += 1.5

    # === Final scoring: combine semantic + KG ===
    final_scores = Counter()
    for art in candidates:
        sem = semantic_scores.get(art, 0)
        kg = kg_scores.get(art, 0)
        edge = edge_scores.get(art, 0)
        final_scores[art] = sem * 100 + kg * 3 + edge * 2

    return [art for art, _ in final_scores.most_common(top_k)]
