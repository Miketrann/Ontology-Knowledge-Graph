"""
V2 Evaluator — Run test_28 questions and compute retrieval accuracy.

Metrics:
- TopK@acc — percentage of questions where ALL reference articles
  are found within the top K retrieved results.
- Top5, Top10, Top20 reported separately (paper-aligned)
"""

import csv
import json
import re
import time
from pathlib import Path

from src.question_processor_v2 import (
    load_ontology,
    process_question,
    decompose_into_stars,
)
from src.subgraph_matcher_v2 import load_kg, match_subgraph_v2, get_kg_embeddings

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TEST_PATH = DATA_DIR / "test_28_blld2019.csv"


def extract_article_refs(text: str) -> set[str]:
    """Extract article references (Điều X) from answer/reference text."""
    refs = set()
    for match in re.finditer(r"Điều\s+(\d+[a-z]?)", text):
        refs.add(f"Điều {match.group(1)}")
    return refs


def run_evaluation(top_k: int = 20, verbose: bool = True):
    print("=" * 60)
    print(f"V2 Evaluation — Pure Algorithm 2 (top_k={top_k})")
    print("=" * 60)

    concepts, relations = load_ontology()
    kg_edges, synonym_dict = load_kg()
    kg_embeddings = get_kg_embeddings(kg_edges)

    print(f"KG: {len(kg_edges)} edges")
    print(f"KG embeddings: {kg_embeddings.shape}")
    print(f"Synonym dict: {len(synonym_dict)} entries")

    test_data = []
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            test_data.append(row)

    print(f"Test questions: {len(test_data)}")
    print("-" * 60)

    correct_at_k = {5: 0, 10: 0, 20: 0}
    total = 0
    results = []

    for i, row in enumerate(test_data):
        question = row["Câu hỏi"]
        ref_text = row.get("Căn cứ", "")
        expected_articles = extract_article_refs(ref_text)

        if not expected_articles:
            continue
        total += 1

        t0 = time.time()

        query_result = process_question(question, concepts, relations)
        stars = decompose_into_stars(query_result)
        retrieved = match_subgraph_v2(
            query_result, stars, kg_edges, synonym_dict,
            top_k=top_k, kg_embeddings=kg_embeddings
        )

        elapsed = time.time() - t0

        for k in [5, 10, 20]:
            retrieved_k = set(retrieved[:k])
            if expected_articles.issubset(retrieved_k):
                correct_at_k[k] += 1

        hit = expected_articles.issubset(set(retrieved[:top_k]))
        result = {
            "idx": total,
            "question": question[:60],
            "expected": sorted(expected_articles),
            "retrieved": retrieved[:10],
            "hit": hit,
            "time": round(elapsed, 2),
            "keyphrases": query_result.get("keyphrases", []),
            "num_stars": len(stars),
        }
        results.append(result)

        if verbose:
            status = "OK" if hit else "MISS"
            print(f"  [{total:2d}] [{status:4s}] {question[:50]}...")
            print(f"       Expected: {sorted(expected_articles)}")
            print(f"       Got:      {retrieved[:8]}")
            if not hit:
                missing = expected_articles - set(retrieved[:top_k])
                print(f"       Missing:  {sorted(missing)}")
            print()

    print("=" * 60)
    print(f"RESULTS (n={total}):")
    for k in [5, 10, 20]:
        acc = correct_at_k[k] / max(total, 1) * 100
        print(f"  Top{k:2d}@acc: {correct_at_k[k]}/{total} = {acc:.1f}%")
    print("=" * 60)

    output = {
        "version": "V2-pure-algo2",
        "top_k": top_k,
        "total": total,
        "accuracy_top5": round(correct_at_k[5] / max(total, 1) * 100, 1),
        "accuracy_top10": round(correct_at_k[10] / max(total, 1) * 100, 1),
        "accuracy_top20": round(correct_at_k[20] / max(total, 1) * 100, 1),
        "details": results,
    }
    output_path = DATA_DIR / "evaluation_v2.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"Saved to: {output_path}")

    return output


if __name__ == "__main__":
    run_evaluation(top_k=20)
