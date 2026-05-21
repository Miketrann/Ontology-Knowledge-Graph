"""
Streamlit Demo — V2: Truy xuất Tri thức Pháp luật Lao động Việt Nam
Ontology-First, Paper-Aligned Approach

Chạy: streamlit run streamlit_app.py
"""

import json
import time
import csv
import re
import os
from pathlib import Path

from dotenv import load_dotenv
import streamlit as st

load_dotenv()

st.set_page_config(
    page_title="V2 Ontology+KG — Luật Lao động VN",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


@st.cache_resource(show_spinner="Đang tải hệ thống V2 Ontology+KG...")
def load_pipeline():
    """Load the V2 QA pipeline (cached across sessions)."""
    import sys
    sys.path.insert(0, str(ROOT))

    from src.question_processor_v2 import load_ontology, process_question, decompose_into_stars
    from src.subgraph_matcher_v2 import load_kg, match_subgraph_v2, get_kg_embeddings, load_article_embeddings

    concepts_data, relations_data = load_ontology()
    kg_edges, synonym_dict = load_kg()
    kg_embs = get_kg_embeddings(kg_edges)
    art_embs, art_ids = load_article_embeddings()

    return {
        "concepts": concepts_data,
        "relations": relations_data,
        "kg_edges": kg_edges,
        "synonym_dict": synonym_dict,
        "kg_embs": kg_embs,
        "art_embs": art_embs,
        "art_ids": art_ids,
        "process_question": process_question,
        "decompose_into_stars": decompose_into_stars,
        "match_subgraph_v2": match_subgraph_v2,
    }


@st.cache_data(show_spinner=False)
def load_test_questions():
    """Load 28 test questions from CSV."""
    csv_path = DATA_DIR / "test_28_blld2019.csv"
    if not csv_path.exists():
        return []
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


@st.cache_data(show_spinner=False)
def load_kg_stats():
    """Load KG statistics for display."""
    stats = {}

    articles_path = DATA_DIR / "articles.json"
    if articles_path.exists():
        articles = json.loads(articles_path.read_text(encoding="utf-8"))
        stats["num_articles"] = len(articles)

    concepts_path = DATA_DIR / "concepts.json"
    if concepts_path.exists():
        concepts = json.loads(concepts_path.read_text(encoding="utf-8"))
        stats["num_concepts"] = len(concepts)

    relations_path = DATA_DIR / "relations.json"
    if relations_path.exists():
        relations = json.loads(relations_path.read_text(encoding="utf-8"))
        stats["num_relations"] = len(relations)

    kg_stats_path = DATA_DIR / "kg_stats_v2.json"
    if kg_stats_path.exists():
        kg_s = json.loads(kg_stats_path.read_text(encoding="utf-8"))
        stats["num_e1"] = kg_s.get("e1_edges", 0)
        stats["num_e2"] = kg_s.get("e2_edges", 0)
        stats["num_total_edges"] = kg_s.get("total_edges", 0)

    return stats


def run_query(question: str, top_k: int = 15):
    """Run V2 retrieval pipeline on a question."""
    pipeline = load_pipeline()

    t0 = time.time()
    result = pipeline["process_question"](
        question, pipeline["concepts"], pipeline["relations"]
    )
    t_process = time.time() - t0

    t1 = time.time()
    stars = pipeline["decompose_into_stars"](result)
    t_star = time.time() - t1

    t2 = time.time()
    retrieved = pipeline["match_subgraph_v2"](
        result, stars, pipeline["kg_edges"], pipeline["synonym_dict"],
        top_k=top_k, kg_embeddings=pipeline["kg_embs"]
    )
    t_match = time.time() - t2

    # Synthesize answer using retrieved articles
    t3 = time.time()
    articles_data = json.loads((DATA_DIR / "articles.json").read_text(encoding="utf-8"))
    articles_map = {a["id"]: a for a in articles_data}

    source_articles = []
    for art_id in retrieved[:10]:
        if art_id in articles_map:
            source_articles.append(articles_map[art_id])

    answer_result = synthesize_answer(question, result, source_articles, pipeline["kg_edges"])
    t_answer = time.time() - t3

    total_time = time.time() - t0

    return {
        "retrieved": retrieved,
        "answer": answer_result.get("answer", ""),
        "citations": answer_result.get("citations", []),
        "confidence": answer_result.get("confidence", "unknown"),
        "keyphrases": result.get("keyphrases", []),
        "focus_entity": result.get("focus_entity", ""),
        "expected_relations": result.get("expected_relations", []),
        "num_stars": len(stars),
        "query_triples": result.get("query_triples", []),
        "timing": {
            "total": round(total_time, 2),
            "question_processing": round(t_process, 2),
            "star_decomposition": round(t_star, 3),
            "subgraph_matching": round(t_match, 2),
            "answer_synthesis": round(t_answer, 2),
        },
    }


def synthesize_answer(question: str, query_result: dict, source_articles: list, kg_edges: list) -> dict:
    """Use GPT-4o to synthesize a natural language answer from retrieved articles."""
    from openai import OpenAI
    import os

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # Build KG knowledge from matched edges
    keyphrases = query_result.get("keyphrases", [])
    kg_knowledge = []
    for edge in kg_edges:
        if any(kp.lower() in edge.get("subject", "").lower() or
               kp.lower() in edge.get("object", "").lower()
               for kp in keyphrases):
            kg_knowledge.append(f"({edge['subject']}) —[{edge['relation']}]→ ({edge['object']})")
            if len(kg_knowledge) >= 15:
                break

    # Build article text
    articles_text = ""
    for art in source_articles[:8]:
        text = art.get("full_text", "")[:800]
        articles_text += f"\n--- {art['id']}: {art.get('title', '')} ---\n{text}\n"

    if not articles_text.strip():
        return {"answer": "Không tìm thấy đủ thông tin để trả lời.", "citations": [], "confidence": "low"}

    prompt = f"""Bạn là chuyên gia tư vấn pháp luật lao động Việt Nam.

### Câu hỏi:
{question}

### Tri thức từ Knowledge Graph:
{chr(10).join(kg_knowledge[:10]) if kg_knowledge else "(không có)"}

### Các Điều luật liên quan:
{articles_text}

### Yêu cầu:
1. Trả lời chính xác, đầy đủ dựa trên các Điều luật được cung cấp
2. DẪN NGUỒN cụ thể (Điều X, khoản Y, điểm Z) cho mỗi ý trong câu trả lời
3. Nếu có nhiều trường hợp, liệt kê rõ ràng
4. Nếu có điều kiện hoặc ngoại lệ, nêu rõ
5. KHÔNG thêm thông tin ngoài văn bản được cung cấp
6. Giữ ngôn ngữ pháp lý chuẩn mực

Trả về JSON:
{{"answer": "câu trả lời đầy đủ", "citations": ["Điều X khoản Y", ...], "confidence": "high | medium | low"}}"""

    try:
        response = client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "gpt-4o"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        return {"answer": f"Lỗi tổng hợp câu trả lời: {e}", "citations": [], "confidence": "low"}


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/scales.png", width=64)
    st.title("⚖️ V2: Luật Lao động VN")
    st.caption("Ontology-First, Paper-Aligned")
    st.divider()

    stats = load_kg_stats()
    if stats:
        st.subheader("📊 Knowledge Graph")
        col1, col2 = st.columns(2)
        col1.metric("Điều luật", stats.get("num_articles", "?"))
        col2.metric("Concepts", stats.get("num_concepts", "?"))
        col1.metric("Relations", stats.get("num_relations", "?"))
        col2.metric("E₁ Triples", f"{stats.get('num_e1', 0):,}")
        st.metric("Tổng edges (E₁+E₂)", f"{stats.get('num_total_edges', 0):,}")
        st.divider()

    st.subheader("⚙️ Tham số")
    top_k = st.slider("Top-K articles", min_value=5, max_value=30, value=20, step=5)

    st.divider()
    st.caption("📖 Bộ luật Lao động 2019 — 220 Điều")
    st.caption("🧠 Model: GPT-4o")
    st.caption("Paper: INFORMATICA Vol.37")


# ─── Main content ─────────────────────────────────────────────────────────────
st.title("🔍 V2: Truy xuất Tri thức Pháp luật Lao động")
st.markdown(
    "Nhập câu hỏi pháp luật lao động → Hệ thống phân tích keyphrases, "
    "semantic matching + KG re-ranking, và trả về Điều luật liên quan."
)

tab_qa, tab_examples, tab_about = st.tabs(["💬 Hỏi đáp", "📋 Câu hỏi mẫu", "ℹ️ Giới thiệu"])

# ─── Tab 1: QA ────────────────────────────────────────────────────────────────
with tab_qa:
    question = st.text_area(
        "Nhập câu hỏi pháp luật lao động:",
        placeholder="Ví dụ: Người lao động có quyền đơn phương chấm dứt hợp đồng lao động trong trường hợp nào?",
        height=100,
    )

    col_btn1, col_btn2 = st.columns([1, 5])
    with col_btn1:
        run_btn = st.button("🚀 Truy vấn", type="primary", use_container_width=True)

    if run_btn and question.strip():
        with st.spinner("Đang xử lý..."):
            result = run_query(question.strip(), top_k=top_k)

        st.divider()

        # Answer
        st.subheader("📝 Câu trả lời")
        confidence = result.get("confidence", "unknown")
        conf_color = {"high": "green", "medium": "orange", "low": "red"}.get(confidence, "gray")
        st.markdown(f"**Độ tin cậy:** :{conf_color}[{confidence}]")
        st.markdown(result.get("answer", "*Không có câu trả lời.*"))

        # Citations
        citations = result.get("citations", [])
        if citations:
            st.subheader("📌 Căn cứ pháp lý")
            st.info(f"**Dẫn nguồn:** {' • '.join(citations)}")

        # Retrieved articles
        retrieved = result["retrieved"]
        if retrieved:
            st.subheader(f"📚 Điều luật liên quan ({len(retrieved)} Điều)")
            st.success(f"{', '.join(retrieved)}")
        else:
            st.warning("Không tìm thấy Điều luật phù hợp.")

        with st.expander("🔧 Chi tiết xử lý", expanded=False):
            timing = result["timing"]
            col_d1, col_d2, col_d3 = st.columns(3)
            col_d1.metric("⏱️ Tổng", f"{timing['total']}s")
            col_d2.metric("⭐ Stars", result["num_stars"])
            col_d3.metric("📄 Retrieved", len(retrieved))

            st.markdown("**Keyphrases:**")
            st.code(", ".join(result["keyphrases"]) if result["keyphrases"] else "(không có)")

            st.markdown("**Focus entity:**")
            st.code(result["focus_entity"] or "(không có)")

            st.markdown("**Relations kỳ vọng:**")
            st.code(", ".join(result["expected_relations"]) if result["expected_relations"] else "(không có)")

            if result["query_triples"]:
                st.markdown("**Query triples:**")
                for t in result["query_triples"][:5]:
                    if isinstance(t, (list, tuple)) and len(t) >= 3:
                        st.write(f"  ({t[0]}) —[{t[1]}]→ ({t[2]})")
                    elif isinstance(t, dict):
                        st.write(f"  ({t.get('subject','?')}) —[{t.get('relation','?')}]→ ({t.get('object','?')})")

            st.markdown("**Timing breakdown:**")
            for step, t in timing.items():
                if step != "total":
                    st.write(f"  - {step}: **{t}s**")

    elif run_btn and not question.strip():
        st.warning("Vui lòng nhập câu hỏi.")

# ─── Tab 2: Example questions ─────────────────────────────────────────────────
with tab_examples:
    st.subheader("📋 28 Câu hỏi Test Set")
    st.caption("Chọn một câu hỏi mẫu để test nhanh hệ thống.")

    test_rows = load_test_questions()

    if not test_rows:
        st.warning("Không tìm thấy file test_28_blld2019.csv")
    else:
        # Load evaluation results for comparison
        eval_path = DATA_DIR / "evaluation_v2.json"
        eval_details = {}
        if eval_path.exists():
            eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
            for d in eval_data.get("details", []):
                eval_details[d["idx"]] = d

        for i, row in enumerate(test_rows):
            difficulty = row.get("Độ khó", "?")
            diff_emoji = {"Dễ": "🟢", "Trung bình": "🟡", "Khó": "🔴"}.get(difficulty, "⚪")

            eval_d = eval_details.get(i + 1, {})
            hit_emoji = "✅" if eval_d.get("hit") else "❌" if eval_d else ""

            with st.expander(f"{diff_emoji} {hit_emoji} Q{i+1}: {row['Câu hỏi'][:80]}"):
                st.markdown(f"**Câu hỏi:** {row['Câu hỏi']}")
                st.markdown(f"**Đáp án tham khảo:** {row.get('Trả lời', 'N/A')}")
                st.markdown(f"**Căn cứ:** `{row.get('Căn cứ', 'N/A')}`")
                st.markdown(f"**Độ khó:** {diff_emoji} {difficulty}")

                if eval_d:
                    st.markdown(f"**V2 Result:** {'✅ Hit' if eval_d.get('hit') else '❌ Miss'}")
                    st.markdown(f"**Retrieved:** `{eval_d.get('retrieved', [])}`")

                if st.button(f"🚀 Chạy Q{i+1}", key=f"run_q{i}"):
                    with st.spinner("Đang truy vấn..."):
                        result = run_query(row["Câu hỏi"], top_k=top_k)

                    confidence = result.get("confidence", "unknown")
                    conf_color = {"high": "green", "medium": "orange", "low": "red"}.get(confidence, "gray")
                    st.markdown(f"**Độ tin cậy:** :{conf_color}[{confidence}]")
                    st.markdown(f"**Trả lời:** {result.get('answer', 'N/A')}")

                    citations = result.get("citations", [])
                    if citations:
                        st.info(f"**Dẫn nguồn:** {' • '.join(citations)}")

                    retrieved = result["retrieved"]
                    if retrieved:
                        st.success(f"**Điều luật:** {', '.join(retrieved)}")
                    st.caption(f"⏱️ {result['timing']['total']}s | "
                              f"⭐ {result['num_stars']} stars | "
                              f"📄 {len(retrieved)} articles")

# ─── Tab 3: About ─────────────────────────────────────────────────────────────
with tab_about:
    st.subheader("ℹ️ V2: Ontology-First, Paper-Aligned")

    kg_stats = load_kg_stats()
    n_concepts = kg_stats.get("num_concepts", "?")
    n_relations = kg_stats.get("num_relations", "?")
    n_e1 = kg_stats.get("num_e1", "?")
    n_e2 = kg_stats.get("num_e2", "?")
    n_total = kg_stats.get("num_total_edges", "?")

    st.markdown(f"""
### Pipeline Architecture (V2)

```
┌──────────────────────────────────────────────────────────────────┐
│  PHASE 1: ONTOLOGY DESIGN                                         │
│  55 relations (R_hirer/R_conc/R_Phrases)                         │
│  305 concepts (enriched: keyphrases, inner_rules, attrs)          │
├──────────────────────────────────────────────────────────────────┤
│  PHASE 2: GPT-4o EXTRACTION (ontology-guided)                    │
│  220 Điều → 1,469 raw triples (keyphrases 1-4 từ)               │
├──────────────────────────────────────────────────────────────────┤
│  PHASE 3: KG OPTIMIZATION (Algorithm 1)                           │
│  TF-IDF filter (α=0.15) + Synonym merge (β=0.92)                │
│  → {n_e1} E₁ + {n_e2} E₂ = {n_total} edges                      │
├──────────────────────────────────────────────────────────────────┤
│  PHASE 4: RETRIEVAL                                               │
│  A) Semantic search (article embeddings) → Top 40 candidates     │
│  B) KG re-ranking (IDF keyphrases + edge matching)               │
│  → Final score = sem×100 + kg×3 + edge×2                        │
└──────────────────────────────────────────────────────────────────┘
```

### Kết quả Evaluation (28 test questions)

| Metric | Score |
|--------|-------|
| Top5@acc | 35.7% |
| Top10@acc | 46.4% |
| Top20@acc | **75.0%** |

### V1 vs V2

| | V1 | V2 |
|---|---|---|
| Model | GPT-4o-mini | GPT-4o |
| Relations | 41 | 55 (phân loại) |
| Keyphrases | 5-10 từ | 1-4 từ |
| Retrieval | Multi-signal | Semantic + KG |
| Top20@acc | 78.6% | 75.0% |

### Tham khảo

Paper: *"Building an ontology-based knowledge graph for legal knowledge representation"*
— INFORMATICA Vol.37
    """)
