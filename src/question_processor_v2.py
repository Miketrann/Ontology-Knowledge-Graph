"""
V2 Question Processor — Paper-aligned query graph construction.

Key differences from V1:
  - Extracts SHORT keyphrases (1-3 words) to match KG keyphrase style
  - Prioritizes concept names (K1) in extraction
  - Provides full concept list for GPT to map against
"""

import json
from pathlib import Path

from openai import OpenAI

from src.config import settings

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

client = OpenAI(api_key=settings.openai_api_key)


def load_ontology():
    concepts = json.load(open(DATA_DIR / "concepts.json", "r", encoding="utf-8"))
    relations = json.load(open(DATA_DIR / "relations.json", "r", encoding="utf-8"))
    return concepts, relations


def process_question(question: str, concepts: list[dict], relations: list[dict]) -> dict:
    """Extract SHORT keyphrases and build query graph."""
    concept_names = sorted(set(
        c["name"] for c in concepts if len(c["name"].split()) <= 3
    ))[:80]

    concept_aliases = set()
    for c in concepts:
        for alias in c.get("aliases", []):
            if len(alias.split()) <= 3:
                concept_aliases.add(alias)
    concept_aliases = sorted(concept_aliases)[:60]

    relation_names = [f"{r['name']}: {r['description']}" for r in relations]

    prompt = f"""Bạn là chuyên gia pháp luật lao động Việt Nam.
Phân tích câu hỏi và trích xuất thông tin theo cấu trúc ontology.

Câu hỏi: "{question}"

### QUY TẮC QUAN TRỌNG:
1. Keyphrases PHẢI ngắn (1-3 từ). VD: "người lao động", "tiền lương", "HĐLĐ", "sa thải"
2. ƯU TIÊN dùng khái niệm từ danh sách ontology bên dưới.
3. Nếu khái niệm dài → rút gọn: "người sử dụng lao động" → "NSDLĐ"
4. Query triples: subject/object cũng phải ngắn (1-3 từ)

### KHÁI NIỆM ONTOLOGY (ưu tiên dùng):
{', '.join(concept_names)}

### VIẾT TẮT/ALIAS:
{', '.join(concept_aliases[:40])}

### QUAN HỆ:
{chr(10).join('- ' + r for r in relation_names)}

### OUTPUT (JSON):
{{
  "keyphrases": ["1-3 từ mỗi keyphrase, lấy từ ontology nếu có"],
  "expected_relations": ["relation_name_1", "relation_name_2"],
  "query_type": "fact_lookup | condition_check | comparison | procedure | definition",
  "focus_entity": "khái niệm chính (1-3 từ)",
  "query_triples": [
    {{"subject": "1-3 từ hoặc ?", "relation": "relation_name", "object": "1-3 từ hoặc ?"}}
  ]
}}

Trong query_triples: "?" = thông tin cần tìm."""

    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        response_format={"type": "json_object"},
    )

    result = json.loads(response.choices[0].message.content)
    result["original_question"] = question
    return result


def decompose_into_stars(query_result: dict) -> list[dict]:
    """Decompose query graph into star subgraphs (Algorithm 2 Step 1)."""
    triples = query_result.get("query_triples", [])
    if not triples:
        return [{
            "center": query_result.get("focus_entity", "?"),
            "edges": [],
            "keyphrases": query_result.get("keyphrases", []),
        }]

    nodes = set()
    for t in triples:
        if t.get("subject") and t["subject"] != "?":
            nodes.add(t["subject"])
        if t.get("object") and t["object"] != "?":
            nodes.add(t["object"])

    if not nodes:
        return [{
            "center": query_result.get("focus_entity", "?"),
            "edges": triples,
            "keyphrases": query_result.get("keyphrases", []),
        }]

    stars = []
    for node in nodes:
        connected_edges = []
        for t in triples:
            if t.get("subject") == node or t.get("object") == node:
                connected_edges.append(t)
        if connected_edges:
            stars.append({
                "center": node,
                "edges": connected_edges,
                "keyphrases": [node],
            })

    return stars if stars else [{
        "center": query_result.get("focus_entity", "?"),
        "edges": triples,
        "keyphrases": query_result.get("keyphrases", []),
    }]


if __name__ == "__main__":
    concepts, relations = load_ontology()
    test_questions = [
        "Người lao động có quyền đơn phương chấm dứt hợp đồng lao động trong trường hợp nào?",
        "Thời gian thử việc tối đa là bao lâu?",
        "Lao động nữ mang thai được hưởng những quyền lợi gì?",
    ]
    for q in test_questions:
        print(f"\nQ: {q}")
        result = process_question(q, concepts, relations)
        print(f"  Keyphrases: {result.get('keyphrases', [])}")
        print(f"  Relations:  {result.get('expected_relations', [])}")
        print(f"  Focus:      {result.get('focus_entity', '?')}")
        stars = decompose_into_stars(result)
        print(f"  Stars:      {len(stars)}")
        for s in stars:
            print(f"    center={s['center']}, edges={len(s['edges'])}")
