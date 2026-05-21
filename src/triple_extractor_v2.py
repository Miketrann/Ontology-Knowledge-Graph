"""
V2 Triple Extractor — Ontology-guided, article-level extraction.

Extracts knowledge triples directly from each article's full_text using GPT-4o,
guided by the ontology schema (relations + concepts).

Key design choices (paper-aligned):
- Input: full_text of each Điều (not simplified_sentences)
- Output: short keyphrases (1-3 words) as subject/object
- Relations constrained to ontology schema
- Target: 30+ triples per Điều
"""

import json
import time
from pathlib import Path

from openai import OpenAI

from src.config import settings

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

client = OpenAI(api_key=settings.openai_api_key)


def load_ontology_schema():
    """Load relations and concept names for prompt guidance."""
    relations = json.load(open(DATA_DIR / "relations.json", encoding="utf-8"))
    concepts = json.load(open(DATA_DIR / "concepts.json", encoding="utf-8"))

    rel_names = [r["name"] for r in relations if r.get("rel_type") != "R_Phrases"]
    concept_names = sorted(set(c["name"].lower() for c in concepts))

    return rel_names, concept_names


def build_extraction_prompt(article_id: str, full_text: str, rel_names: list, concept_names: list) -> str:
    rel_list = ", ".join(rel_names)
    concept_sample = ", ".join(concept_names[:80])

    return f"""Trích xuất TẤT CẢ tri thức pháp lý từ Điều luật sau thành bộ ba (subject, relation, object).

QUY TẮC:
1. Subject/Object: 1-4 từ. Dùng viết tắt: NLĐ, NSDLĐ, HĐLĐ  
2. Mỗi khoản/điểm → 3-5 bộ ba (bao gồm quyền, nghĩa vụ, cấm, điều kiện, thời hạn, mức/số liệu, ngoại lệ)
3. Ưu tiên dùng relation từ danh sách: {rel_list}
4. Nếu không khớp chính xác, dùng relation gần nghĩa nhất từ danh sách
5. Ưu tiên concepts: {concept_sample}

Điều {article_id}:
{full_text}

Output JSON: {{"triples": [{{"subject": "...", "relation": "...", "object": "..."}}]}}
Tối thiểu 20 bộ ba nếu Điều có nhiều nội dung."""


RELATION_MAP = {
    "không_hoàn_thành": "có_điều_kiện",
    "bị_ốm_đau": "có_điều_kiện",
    "bị ốm đau": "có_điều_kiện",
    "không_có_mặt": "có_điều_kiện",
    "tự_ý_bỏ_việc": "khi_vi_phạm",
    "xem_xét": "có_quyền",
    "ban_hành": "có_thẩm_quyền",
    "cung_cấp": "có_nghĩa_vụ",
    "phải": "có_nghĩa_vụ",
    "được": "có_quyền",
    "cần": "có_điều_kiện",
    "quy_định": "được_quy_định_tại",
    "theo": "được_quy_định_tại",
    "liên_quan": "áp_dụng_cho",
}


def map_relation(rel: str, valid_rels: set) -> str | None:
    """Map a relation to the closest valid schema relation."""
    if rel in valid_rels:
        return rel
    normalized = rel.replace(" ", "_").lower()
    if normalized in valid_rels:
        return normalized
    if normalized in RELATION_MAP:
        return RELATION_MAP[normalized]
    for key, mapped in RELATION_MAP.items():
        if key in normalized:
            return mapped
    return rel


def extract_triples_for_article(article: dict, rel_names: list, concept_names: list) -> list[dict]:
    """Extract triples from a single article using GPT-4o."""
    article_id = article["id"]
    full_text = article["full_text"]

    if len(full_text.strip()) < 30:
        return []

    prompt = build_extraction_prompt(article_id, full_text, rel_names, concept_names)
    valid_rels = set(rel_names)

    try:
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            response_format={"type": "json_object"},
            max_tokens=4000,
        )
        content = response.choices[0].message.content
        data = json.loads(content)

        if isinstance(data, dict):
            triples = data.get("triples", data.get("result", []))
            if not isinstance(triples, list):
                for v in data.values():
                    if isinstance(v, list):
                        triples = v
                        break
                else:
                    triples = []
        elif isinstance(data, list):
            triples = data
        else:
            triples = []

        valid = []
        for t in triples:
            if not isinstance(t, dict):
                continue
            subj = str(t.get("subject", "")).strip()
            rel = str(t.get("relation", "")).strip()
            obj = str(t.get("object", "")).strip()
            if not (subj and rel and obj):
                continue
            if len(subj.split()) > 5 or len(obj.split()) > 5:
                continue
            mapped_rel = map_relation(rel, valid_rels)
            valid.append({
                "subject": subj.lower(),
                "relation": mapped_rel,
                "object": obj.lower(),
                "source": article_id,
            })

        return valid

    except Exception as e:
        print(f"  ERROR {article_id}: {e}")
        return []


def run_extraction(batch_size: int = 5):
    """Run extraction on all articles with checkpointing."""
    articles = json.load(open(DATA_DIR / "articles.json", encoding="utf-8"))
    rel_names, concept_names = load_ontology_schema()

    checkpoint_path = DATA_DIR / "_triples_v2_checkpoint.json"
    output_path = DATA_DIR / "triples_raw_v2.json"

    if checkpoint_path.exists():
        checkpoint = json.load(open(checkpoint_path, encoding="utf-8"))
        all_triples = checkpoint.get("triples", [])
        done_ids = set(checkpoint.get("done_ids", []))
        print(f"Resumed from checkpoint: {len(done_ids)} articles done, {len(all_triples)} triples")
    else:
        all_triples = []
        done_ids = set()

    remaining = [a for a in articles if a["id"] not in done_ids]
    print(f"Remaining: {len(remaining)} articles")
    print(f"Relations: {len(rel_names)}, Concepts: {len(concept_names)}")

    for i, article in enumerate(remaining):
        triples = extract_triples_for_article(article, rel_names, concept_names)
        all_triples.extend(triples)
        done_ids.add(article["id"])

        count_str = f"{len(triples):2d} triples"
        print(f"  [{len(done_ids):3d}/{len(articles)}] {article['id']:10s}: {count_str}")

        if (i + 1) % batch_size == 0:
            checkpoint_data = {"triples": all_triples, "done_ids": sorted(done_ids)}
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(checkpoint_data, f, ensure_ascii=False)

        time.sleep(0.3)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_triples, f, ensure_ascii=False, indent=2)

    if checkpoint_path.exists():
        checkpoint_path.unlink()

    print(f"\nDone! Total: {len(all_triples)} triples from {len(done_ids)} articles")
    print(f"Avg: {len(all_triples)/max(len(done_ids),1):.1f} triples/article")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    run_extraction()
