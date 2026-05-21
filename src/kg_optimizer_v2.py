"""
V2 KG Optimizer — Paper-faithful implementation (Algorithm 1).

Paper Section 4.3:
  Step 1.1: Compute TF-IDF per keyphrase
  Step 1.2: Filter if TF*IDF <= alpha (0.15)
  Step 2.1: Synonym dictionary equivalence check
  Step 2.2: Cosine similarity merge (beta = 0.92)

Key differences from V1:
  - Short keyphrases (1-3 words) → more repetition → TF-IDF filter more effective
  - Expects 30-50% reduction (paper reports 44%)
  - Cleaner E2 edges (concept-level co-occurrence)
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
TRIPLES_PATH = DATA_DIR / "triples_raw_v2.json"
ARTICLES_PATH = DATA_DIR / "articles.json"
RELATIONS_PATH = DATA_DIR / "relations.json"
CONCEPTS_PATH = DATA_DIR / "concepts.json"
SYNONYM_DICT_PATH = DATA_DIR / "synonym_dict.json"
OUTPUT_PATH = DATA_DIR / "kg_optimized_v2.json"
STATS_PATH = DATA_DIR / "kg_stats_v2.json"

client = OpenAI(api_key=settings.openai_api_key)

BETA = 0.92  # Merge threshold (paper)
C_MIN = 0.5  # TF smoothing parameter
ALPHA = 0.15  # TF-IDF filter threshold (paper Section 4.3)
MAX_E2_PER_ARTICLE = 15

RELATION_REMAP = {
    "khuyến_khích": "khuyến_khích",
    "khuyến khích": "khuyến_khích",
    "thúc_đẩy": "khuyến_khích",
    "thỏa thuận": "thỏa_thuận",
    "thỏa_thuận": "thỏa_thuận",
    "được_thỏa_thuận": "thỏa_thuận",
    "được_ký_kết": "thỏa_thuận",
    "có_thẩm_quyền": "có_thẩm_quyền",
    "quyết định": "có_thẩm_quyền",
    "ra_quyết_định": "có_thẩm_quyền",
    "làm_cơ_sở": "làm_cơ_sở",
    "được_điều_chỉnh_dựa_trên": "làm_cơ_sở",
    "được_xác_lập_theo": "làm_cơ_sở",
    "được_tính_theo": "được_tính_theo",
    "tính_theo": "được_tính_theo",
    "là": "thuộc_loại",
    "trở_thành": "thuộc_loại",
    "có_thể": "có_quyền",
    "có_quyền_yêu_cầu": "có_quyền",
    "thực hiện": "có_nghĩa_vụ",
    "tiếp_tục": "có_nghĩa_vụ",
    "duy_trì": "có_nghĩa_vụ",
    "bảo_đảm": "có_nghĩa_vụ",
    "tôn_trọng": "có_nghĩa_vụ",
    "giao": "có_trách_nhiệm",
    "có_hiệu_lực": "có_thời_hạn",
    "quy định": "được_quy_định_tại",
    "quy_định": "được_quy_định_tại",
    "không_đúng": "bị_cấm",
    "không_phải_trả": "ngoại_trừ",
    "không_có_nghĩa_vụ": "ngoại_trừ",
    "bảo_vệ": "được_bảo_vệ",
    "liên_quan_đến": "áp_dụng_cho",
    "được_thực_hiện": "áp_dụng_cho",
    "hủy_bỏ": "dẫn_đến",
    "thành_lập": "bao_gồm",
    "ban_hành": "do_cơ_quan",
    "có_biện_pháp": "xử_lý_bằng",
    "giải_quyết": "xử_lý_bằng",
    "bằng": "bằng_mức",
    "hỗ_trợ": "được_hỗ_trợ",
    "có_chính_sách": "có_chính_sách",
    "giám_sát": "giám_sát",
    "kiểm_tra": "giám_sát",
    "được_công_nhận": "được_công_nhận",
    "công_nhận": "được_công_nhận",
    "được_ưu_tiên": "được_ưu_tiên",
    "ưu_tiên": "được_ưu_tiên",
    "phụ_thuộc_vào": "phụ_thuộc_vào",
    "phụ_thuộc": "phụ_thuộc_vào",
    "căn_cứ_vào": "phụ_thuộc_vào",
    "chịu_trách_nhiệm_trước": "chịu_trách_nhiệm_trước",
    "phải": "có_nghĩa_vụ",
    "thực_hiện": "có_nghĩa_vụ",
    "thông_báo": "có_nghĩa_vụ",
    "tham_gia": "được_tham_gia",
    "tuyển": "có_quyền",
    "đào_tạo": "có_trách_nhiệm",
    "được_trả": "được_hưởng",
    "không_phải": "ngoại_trừ",
    "quyết_định": "có_thẩm_quyền",
}


def load_triples() -> list[dict]:
    with open(TRIPLES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_articles() -> list[dict]:
    with open(ARTICLES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_valid_relations() -> set[str]:
    with open(RELATIONS_PATH, "r", encoding="utf-8") as f:
        rels = json.load(f)
    return set(r["name"] for r in rels)


def load_concepts() -> list[dict]:
    if CONCEPTS_PATH.exists():
        with open(CONCEPTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


# --- Step 1: Normalize entities ---

def normalize_entity(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_triples(triples: list[dict]) -> list[dict]:
    for t in triples:
        t["subject"] = normalize_entity(t["subject"])
        t["object"] = normalize_entity(t["object"])
    return triples


# --- Step 2: Remap hallucinated relations ---

def remap_relations(triples: list[dict], valid: set[str]) -> list[dict]:
    remapped = 0
    dropped = 0
    result = []
    for t in triples:
        r = t["relation"]
        if r in valid:
            result.append(t)
        elif r in RELATION_REMAP:
            t["relation_original"] = r
            t["relation"] = RELATION_REMAP[r]
            remapped += 1
            result.append(t)
        else:
            dropped += 1
    print(f"  Remap: {remapped} remapped, {dropped} dropped")
    return result


# --- Step 3: Deduplication ---

def dedup_triples(triples: list[dict]) -> list[dict]:
    seen = {}
    result = []
    exact_dupes = 0
    for t in triples:
        key = (t["subject"], t["relation"], t["object"])
        if key in seen:
            exact_dupes += 1
            existing = result[seen[key]]
            sources = set()
            for s in [existing.get("source", ""), t.get("source", "")]:
                if s:
                    sources.update(s.split("; "))
            existing["source"] = "; ".join(sorted(sources))
            existing["merged_count"] = existing.get("merged_count", 1) + 1
            continue
        seen[key] = len(result)
        t["merged_count"] = t.get("merged_count", 1)
        result.append(t)

    if exact_dupes:
        print(f"  Exact dedup: merged {exact_dupes} duplicates")
    return result


# --- Step 3b: Synonym normalization ---

def load_synonym_dict() -> dict[str, list[str]]:
    if SYNONYM_DICT_PATH.exists():
        with open(SYNONYM_DICT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def build_canonical_map(synonym_dict: dict[str, list[str]]) -> dict[str, str]:
    """Map each synonym → canonical form (shortest 2-3 word form)."""
    visited = set()
    canonical_map = {}

    for word, synonyms in synonym_dict.items():
        if word in visited:
            continue
        group = {word} | set(synonyms)
        for s in synonyms:
            if s in synonym_dict:
                group.update(synonym_dict[s])

        viable = [g for g in group if 2 <= len(g.split()) <= 3 and not g.isupper() and len(g) > 3]
        if viable:
            canonical = min(viable, key=lambda x: len(x))
        else:
            canonical = max(group, key=lambda x: len(x))

        for member in group:
            if member != canonical:
                canonical_map[member] = canonical
            visited.add(member)

    return canonical_map


def apply_synonym_normalization(triples: list[dict], canonical_map: dict[str, str]) -> list[dict]:
    """Replace rare keyphrases with canonical form."""
    kp_articles: dict[str, set[str]] = defaultdict(set)
    for t in triples:
        src = t.get("source", "")
        kp_articles[t["subject"]].add(src)
        kp_articles[t["object"]].add(src)

    replacements = 0
    for t in triples:
        for field in ["subject", "object"]:
            val = t[field]
            if val in canonical_map and canonical_map[val] != val:
                if len(kp_articles.get(val, set())) <= 5:
                    t[field] = canonical_map[val]
                    replacements += 1
    print(f"  Synonym normalization: {replacements} replacements")
    return triples


# --- Step 4: TF-IDF (Paper formulas 4 + 5) ---

def compute_tfidf(triples: list[dict]) -> dict[str, float]:
    """
    Paper formula:
      TF(k, d) = c + (1-c) * n_k / max_n
      IDF(k, d) = log(|total_unique_keyphrases| / (1 + |articles_containing_k|))
    """
    article_keyphrases: dict[str, set[str]] = defaultdict(set)
    keyphrase_count: Counter = Counter()

    for t in triples:
        src = t.get("source", "unknown")
        s, o = t["subject"], t["object"]
        article_keyphrases[src].add(s)
        article_keyphrases[src].add(o)
        keyphrase_count[s] += 1
        keyphrase_count[o] += 1

    all_unique: set[str] = set()
    for phrases in article_keyphrases.values():
        all_unique.update(phrases)
    total_unique = len(all_unique)

    keyphrase_articles: dict[str, set[str]] = defaultdict(set)
    for article, phrases in article_keyphrases.items():
        for p in phrases:
            keyphrase_articles[p].add(article)

    max_n = max(keyphrase_count.values()) if keyphrase_count else 1

    raw_scores = {}
    for k, n_k in keyphrase_count.items():
        tf = C_MIN + (1 - C_MIN) * (n_k / max_n)
        m_k = len(keyphrase_articles.get(k, set()))
        idf = math.log(total_unique / (1 + m_k)) if total_unique > 0 else 0
        raw_scores[k] = tf * idf

    # Normalize to [0, 1]
    if raw_scores:
        min_s = min(raw_scores.values())
        max_s = max(raw_scores.values())
        rng = max_s - min_s if max_s > min_s else 1.0
        tfidf = {k: (v - min_s) / rng for k, v in raw_scores.items()}
    else:
        tfidf = {}

    n_low = sum(1 for v in tfidf.values() if v < ALPHA)
    print(f"  TF-IDF: {total_unique} keyphrases, {n_low} below alpha={ALPHA}")
    return tfidf


def filter_by_tfidf(triples: list[dict], tfidf: dict[str, float]) -> list[dict]:
    """Paper Step 1.2: Remove triple if BOTH subject and object have TF-IDF <= alpha."""
    filtered = []
    removed = 0
    for t in triples:
        s_score = tfidf.get(t["subject"], 0.5)
        o_score = tfidf.get(t["object"], 0.5)
        if max(s_score, o_score) > ALPHA:
            filtered.append(t)
        else:
            removed += 1
    print(f"  TF-IDF filter (alpha={ALPHA}): removed {removed}, kept {len(filtered)}")
    return filtered


# --- Step 5: Merge equivalent triples (beta) ---

def get_embeddings(texts: list[str], batch_size: int = 100) -> np.ndarray:
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embeddings.create(
            model=settings.embedding_model,
            input=batch,
        )
        batch_embs = [r.embedding for r in response.data]
        all_embeddings.extend(batch_embs)
    return np.array(all_embeddings)


def merge_equivalent_triples(triples: list[dict], beta: float) -> list[dict]:
    """Paper Step 2.2: Merge triples with cosine similarity >= beta (same relation)."""
    if len(triples) == 0:
        return triples

    triple_texts = [f"{t['subject']} {t['relation']} {t['object']}" for t in triples]
    print(f"  Computing embeddings for {len(triple_texts)} triples...")
    embeddings = get_embeddings(triple_texts)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normalized = embeddings / norms

    merged_flags = [False] * len(triples)
    groups = []

    for i in range(len(triples)):
        if merged_flags[i]:
            continue
        group = [i]
        merged_flags[i] = True

        similarities = normalized[i] @ normalized.T
        for j in range(i + 1, len(triples)):
            if merged_flags[j]:
                continue
            if triples[i]["relation"] != triples[j]["relation"]:
                continue
            if similarities[j] >= beta:
                group.append(j)
                merged_flags[j] = True
        groups.append(group)

    result = []
    merge_count = 0
    for group in groups:
        rep = triples[group[0]].copy()
        if len(group) > 1:
            merge_count += len(group) - 1
            sources = set()
            for idx in group:
                src = triples[idx].get("source", "")
                if src:
                    for s in src.split("; "):
                        sources.add(s.strip())
            rep["source"] = "; ".join(sorted(sources))
            rep["merged_count"] = sum(triples[idx].get("merged_count", 1) for idx in group)
        result.append(rep)

    print(f"  Merge (beta={beta}): {len(triples)} -> {len(result)} ({merge_count} merged)")
    return result


# --- Step 6: Concept E2 edges ---

def create_e2_edges(triples: list[dict]) -> list[dict]:
    """Paper E2: co-occurrence edges between ALL keyphrases in same article."""
    article_keyphrases: dict[str, set[str]] = defaultdict(set)
    for t in triples:
        src = t.get("source", "unknown")
        article_keyphrases[src].add(t["subject"])
        article_keyphrases[src].add(t["object"])

    existing_pairs = set()
    for t in triples:
        existing_pairs.add((t["subject"], t["object"]))
        existing_pairs.add((t["object"], t["subject"]))

    e2_edges = []
    seen_pairs = set()
    for article, kps in article_keyphrases.items():
        kps_list = sorted(kps)
        pairs_added = 0
        for i in range(len(kps_list)):
            for j in range(i + 1, len(kps_list)):
                if pairs_added >= MAX_E2_PER_ARTICLE:
                    break
                c1, c2 = kps_list[i], kps_list[j]
                if (c1, c2) in seen_pairs or (c2, c1) in seen_pairs:
                    continue
                if (c1, c2) in existing_pairs:
                    continue
                seen_pairs.add((c1, c2))
                e2_edges.append({
                    "subject": c1,
                    "relation": "đồng_xuất_hiện",
                    "object": c2,
                    "source": article,
                    "edge_type": "E2",
                    "merged_count": 1,
                })
                pairs_added += 1
            if pairs_added >= MAX_E2_PER_ARTICLE:
                break

    print(f"  E2 edges: {len(e2_edges)} from {len(article_keyphrases)} articles")
    return e2_edges


# --- Step 6b: K1 concept linking (paper K1 = concept names as keyphrases) ---

def create_k1_triples(concepts: list[dict]) -> list[dict]:
    """
    Paper K1: Each concept name becomes an explicit keyphrase node in the KG.
    This links concept names to their source articles via 'thuộc_loại' relation.
    """
    k1_triples = []
    for c in concepts:
        name = c["name"].lower().strip()
        source = c.get("source", "")
        if not source or not name:
            continue
        parent = c.get("parent")
        category = c.get("category", "khái_niệm")

        # Create a triple linking concept to its category/parent
        if parent:
            parent_concept = next((pc for pc in concepts if pc.get("id") == parent), None)
            if parent_concept:
                k1_triples.append({
                    "subject": name,
                    "relation": "thuộc_loại",
                    "object": parent_concept["name"].lower().strip(),
                    "source": source.split(";")[0].strip(),
                    "is_K1": True,
                    "merged_count": 1,
                })

        # Create triples linking concept aliases to the concept name
        for alias in c.get("aliases", []):
            alias_l = alias.lower().strip()
            if alias_l and alias_l != name and len(alias_l) > 1:
                k1_triples.append({
                    "subject": alias_l,
                    "relation": "tương_đương",
                    "object": name,
                    "source": source.split(";")[0].strip(),
                    "is_K1": True,
                    "merged_count": 1,
                })

    print(f"  K1 concept triples: {len(k1_triples)} (hierarchy + aliases)")
    return k1_triples


# --- Step 7: Weight computation (for reference, NOT used in retrieval) ---

def compute_weights(triples: list[dict], tfidf: dict[str, float]) -> list[dict]:
    for t in triples:
        if t.get("edge_type") == "E2":
            t["weight"] = 0.3
            continue
        s_score = tfidf.get(t["subject"], 0.5)
        o_score = tfidf.get(t["object"], 0.5)
        freq_bonus = min(t.get("merged_count", 1) * 0.05, 0.2)
        t["weight"] = round((s_score + o_score) / 2 + freq_bonus, 4)
    triples.sort(key=lambda x: -x.get("weight", 0))
    return triples


# --- Step 8: Classify relation types ---

def classify_relations(triples: list[dict]) -> list[dict]:
    with open(RELATIONS_PATH, "r", encoding="utf-8") as f:
        rels = json.load(f)
    rel_type_map = {r["name"]: r.get("rel_type", "R_conc") for r in rels}

    for t in triples:
        if t.get("edge_type") == "E2":
            t["rel_type"] = "R_Phrases"
        else:
            t["rel_type"] = rel_type_map.get(t["relation"], "R_conc")
    return triples


# --- Main ---

def run_optimization():
    triples = load_triples()
    valid_rels = load_valid_relations()
    concepts = load_concepts()
    print(f"Raw triples: {len(triples)}")

    print("\n--- Step 1: Normalize ---")
    triples = normalize_triples(triples)

    print("\n--- Step 2: Remap relations ---")
    triples = remap_relations(triples, valid_rels)

    print("\n--- Step 3: Deduplication ---")
    triples = dedup_triples(triples)
    print(f"  After dedup: {len(triples)}")

    print("\n--- Step 3b: Synonym normalization ---")
    synonym_dict = load_synonym_dict()
    if synonym_dict:
        canonical_map = build_canonical_map(synonym_dict)
        triples = apply_synonym_normalization(triples, canonical_map)
        triples = dedup_triples(triples)
        print(f"  After synonym dedup: {len(triples)}")

    print("\n--- Step 4: TF-IDF filter ---")
    tfidf = compute_tfidf(triples)
    triples = filter_by_tfidf(triples, tfidf)

    print("\n--- Step 5: Merge equivalent triples ---")
    triples = merge_equivalent_triples(triples, BETA)

    print("\n--- Step 6: E2 edges ---")
    e2_edges = create_e2_edges(triples)

    print("\n--- Step 6b: K1 concept linking ---")
    k1_triples = create_k1_triples(concepts)

    all_edges = triples + k1_triples + e2_edges

    print("\n--- Step 7: Compute weights ---")
    all_edges = compute_weights(all_edges, tfidf)

    print("\n--- Step 8: Classify relations ---")
    all_edges = classify_relations(all_edges)

    # Save
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_edges, f, ensure_ascii=False, indent=2)

    e1_count = sum(1 for t in all_edges if t.get("edge_type") != "E2")
    e2_count = sum(1 for t in all_edges if t.get("edge_type") == "E2")

    stats = {
        "version": "V2.0",
        "raw_triples": len(load_triples()),
        "e1_edges": e1_count,
        "e2_edges": e2_count,
        "total_edges": len(all_edges),
        "beta": BETA,
        "alpha": ALPHA,
        "c_min": C_MIN,
    }
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"V2 KG Optimization Summary")
    print(f"{'='*60}")
    print(f"Raw triples:     {stats['raw_triples']}")
    print(f"E1 edges:        {e1_count}")
    print(f"E2 edges:        {e2_count}")
    print(f"Total:           {len(all_edges)}")
    reduction = (1 - e1_count / max(stats['raw_triples'], 1)) * 100
    print(f"Reduction:       {reduction:.1f}%")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_optimization()
