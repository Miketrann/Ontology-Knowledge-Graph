"""
V2 QA Pipeline — Paper-aligned end-to-end QA.

Pipeline:
  Question → QuestionProcessor V2 → StarDecomposition → SubgraphMatcher V2 → AnswerSynthesizer
"""

import json
import time
from pathlib import Path

from src.question_processor_v2 import (
    load_ontology,
    process_question,
    decompose_into_stars,
)
from src.subgraph_matcher_v2 import (
    load_kg,
    load_articles,
    match_subgraph_v2,
    get_source_articles,
    KeyphraseIndex,
)
from src.config import settings

from openai import OpenAI


def synthesize_answer(question: str, matched_triples: list[dict], source_articles: list[dict]) -> dict:
    client = OpenAI(api_key=settings.openai_api_key)
    kg_text = "\n".join(
        f"({t['subject']}) —[{t['relation']}]→ ({t['object']})"
        for t in matched_triples[:15]
    )
    articles_text = "\n".join(
        f"--- {a['id']}: {a.get('title','')} ---\n{a.get('full_text','')[:800]}"
        for a in source_articles[:8]
    )
    if not articles_text.strip():
        return {"answer": "Không tìm thấy đủ thông tin.", "citations": [], "confidence": "low",
                "source_articles": [], "num_articles_used": 0}
    prompt = f"""Bạn là chuyên gia pháp luật lao động Việt Nam.
### Câu hỏi: {question}
### Tri thức KG:\n{kg_text}
### Điều luật:\n{articles_text}
### Yêu cầu: Trả lời đầy đủ, dẫn nguồn (Điều X khoản Y). JSON:
{{"answer":"...","citations":["Điều X khoản Y",...],"confidence":"high|medium|low"}}"""
    try:
        resp = client.chat.completions.create(
            model=settings.llm_model, messages=[{"role": "user", "content": prompt}],
            temperature=0.1, response_format={"type": "json_object"},
        )
        result = json.loads(resp.choices[0].message.content)
    except Exception as e:
        result = {"answer": f"Error: {e}", "citations": [], "confidence": "low"}
    result["source_articles"] = [a["id"] for a in source_articles]
    result["num_articles_used"] = len(source_articles)
    return result


class OntologyQAPipelineV2:
    def __init__(self):
        print("Loading V2 Ontology+KG resources...")
        self.concepts, self.relations = load_ontology()
        self.kg_triples = load_kg()
        self.articles_map = load_articles()
        self.kp_index = KeyphraseIndex(self.kg_triples)
        print(f"  Concepts:    {len(self.concepts)}")
        print(f"  Relations:   {len(self.relations)}")
        print(f"  KG triples:  {len(self.kg_triples)}")
        print(f"  Keyphrases:  {len(self.kp_index.keyphrases)}")
        print(f"  Articles:    {len(self.articles_map)}")
        print("V2 Pipeline ready.")

    def answer(self, question: str, top_k: int = 15, verbose: bool = False) -> dict:
        t0 = time.time()

        query_result = process_question(question, self.concepts, self.relations)
        t1 = time.time()

        stars = decompose_into_stars(query_result)
        t2 = time.time()

        matches = match_subgraph_v2(
            query_result, stars, self.kg_triples, top_k=top_k, kp_index=self.kp_index
        )
        t3 = time.time()

        source_articles = get_source_articles(matches, self.articles_map)
        t4 = time.time()

        result = synthesize_answer(question, matches, source_articles)
        t5 = time.time()

        result["timing"] = {
            "question_processing": round(t1 - t0, 2),
            "star_decomposition": round(t2 - t1, 4),
            "subgraph_matching": round(t3 - t2, 2),
            "article_retrieval": round(t4 - t3, 4),
            "answer_synthesis": round(t5 - t4, 2),
            "total": round(t5 - t0, 2),
        }

        result["debug"] = {
            "keyphrases": query_result.get("keyphrases", []),
            "expected_relations": query_result.get("expected_relations", []),
            "query_type": query_result.get("query_type", "?"),
            "focus_entity": query_result.get("focus_entity", "?"),
            "num_stars": len(stars),
            "num_matches": len(matches),
            "top_match": (
                f"{matches[0]['subject']} —{matches[0]['relation']}→ {matches[0]['object']}"
                if matches else "none"
            ),
        }

        if verbose:
            print(f"\n{'─'*60}")
            print(f"Q: {question}")
            print(f"  Keyphrases: {result['debug']['keyphrases']}")
            print(f"  Relations:  {result['debug']['expected_relations']}")
            print(f"  Matches:    {result['debug']['num_matches']} triples")
            print(f"  Articles:   {result['num_articles_used']} source articles")
            print(f"  Confidence: {result.get('confidence', '?')}")
            print(f"  Time:       {result['timing']['total']}s")
            print(f"\nA: {result['answer'][:300]}...")
            print(f"  Citations: {result.get('citations', [])}")

        return result

    def batch_answer(self, questions: list[str], verbose: bool = True) -> list[dict]:
        results = []
        for i, q in enumerate(questions):
            print(f"\n[{i+1}/{len(questions)}] {q[:60]}...")
            result = self.answer(q, verbose=verbose)
            results.append(result)
        return results


if __name__ == "__main__":
    pipeline = OntologyQAPipelineV2()

    test_questions = [
        "Người lao động có quyền đơn phương chấm dứt hợp đồng lao động trong trường hợp nào?",
        "Thời gian thử việc tối đa là bao lâu?",
        "Mức lương thử việc tối thiểu là bao nhiêu phần trăm?",
    ]

    for q in test_questions:
        result = pipeline.answer(q, verbose=True)
