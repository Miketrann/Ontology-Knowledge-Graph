# Legal Knowledge Retrieval using Ontology + Knowledge Graph

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://python.org)
[![GPT-4o](https://img.shields.io/badge/LLM-GPT--4o-green.svg)](https://openai.com)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-red.svg)](https://streamlit.io)

An ontology-based knowledge graph system for retrieving relevant legal articles from Vietnam's Labor Code 2019 (220 articles, 17 chapters). Given a natural language legal question, the system extracts keyphrases, matches against a structured knowledge graph, and returns the most relevant legal provisions with citations.

> **Reference documents:**
> - Research paper (Vietnamese translation): [`docs/paper_infor617_vi.md`](docs/paper_infor617_vi.md)
> - Development log: [`docs/nhat-ky-v2`](docs/nhat-ky-v2)

## Results

| Metric | Score |
|--------|-------|
| Top-5 Accuracy | 35.7% |
| Top-10 Accuracy | 46.4% |
| Top-20 Accuracy | **75.0%** |

Evaluated on 28 legal scenario questions with expert-annotated ground truth articles.

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  PHASE 1: ONTOLOGY DESIGN                                         │
│  55 relations (R_hirer / R_conc / R_Phrases)                     │
│  305 concepts (enriched: keyphrases, inner_rules, attrs)          │
├──────────────────────────────────────────────────────────────────┤
│  PHASE 2: GPT-4o EXTRACTION (ontology-guided)                    │
│  220 articles → 1,469 raw triples (keyphrases: 1-4 words)       │
│  90% relation schema compliance                                   │
├──────────────────────────────────────────────────────────────────┤
│  PHASE 3: KG OPTIMIZATION (Algorithm 1)                           │
│  TF-IDF filter (α=0.15) + Synonym merge (β=0.92)                │
│  → 3,200 edges (1,308 E₁ knowledge + 1,892 E₂ co-occurrence)    │
├──────────────────────────────────────────────────────────────────┤
│  PHASE 4: RETRIEVAL                                               │
│  A) Semantic search (article embeddings) → Top-40 candidates     │
│  B) KG re-ranking (IDF keyphrases + Algorithm 2 edge matching)   │
│  Final score = semantic × 100 + kg × 3 + edge × 2               │
└──────────────────────────────────────────────────────────────────┘
```

## Quick Start

```bash
# 1. Clone
git clone git@github.com:Miketrann/ontology-knowledgegraph.git
cd ontology-knowledgegraph

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API key
cp .env.example .env
# Edit .env and add your OpenAI API key

# 4. Run the demo
streamlit run streamlit_app.py

# 5. View the presentation notebook (no API key needed)
jupyter notebook notebooks/ontology_kg_v2_presentation.ipynb
```

## Project Structure

```
├── README.md
├── requirements.txt
├── .env.example
├── streamlit_app.py              # Interactive demo (Streamlit)
├── src/                          # Pipeline source code
│   ├── config.py                 # Settings & environment
│   ├── triple_extractor_v2.py    # Phase 2: GPT-4o extraction
│   ├── kg_optimizer_v2.py        # Phase 3: KG optimization (Algorithm 1)
│   ├── question_processor_v2.py  # Phase 4: Query graph construction
│   ├── subgraph_matcher_v2.py    # Phase 4: Retrieval (semantic + KG)
│   ├── evaluator_v2.py           # Evaluation on test set
│   └── qa_pipeline_v2.py         # End-to-end QA pipeline
├── data/                         # Pre-built data (ready to use)
│   ├── articles.json             # 220 parsed articles
│   ├── concepts.json             # 305 enriched concepts
│   ├── relations.json            # 55 classified relations
│   ├── kg_optimized_v2.json      # 3,200 optimized KG edges
│   ├── triples_raw_v2.json       # 1,469 raw triples
│   ├── evaluation_v2.json        # Evaluation results
│   ├── test_28_blld2019.csv      # 28 test questions
│   ├── _article_embeddings_v2.npy  # Cached embeddings
│   └── ...
├── results/                      # Pre-generated charts for presentation
│   ├── v2_kg_before_after.png    # KG optimization visualization
│   ├── v2_evaluation_results.png # Accuracy charts
│   └── ... (13 charts total)
├── docs/                         # Reference materials
│   ├── paper_infor617_vi.md      # Research paper (Vietnamese)
│   └── nhat-ky-v2               # Development log
└── notebooks/
    └── ontology_kg_v2_presentation.ipynb  # Full presentation notebook
```

## Methodology

Based on: *"Building an ontology-based knowledge graph for legal knowledge representation"* — INFORMATICA Vol.37

Key formulas:
- **Ontology model**: `K = (Conc, Rel, Rules) ⊕ (Keyphrases, Rela, weight)`
- **Relations**: `Rel := R_hirer ∪ R_conc ∪ R_Phrases`
- **TF-IDF**: `TF(k,d) = 0.5 + 0.5 × n_kd / max_n`, `IDF(k,d) = log(N / (1+M))`
- **Algorithm 1**: TF-IDF filter + synonym/similarity merge
- **Algorithm 2**: Star decomposition + per-edge matching + intersection

## Tech Stack

- **LLM**: OpenAI GPT-4o (extraction + query processing + answer synthesis)
- **Embeddings**: text-embedding-3-small (1536-dim)
- **Frontend**: Streamlit
- **Data**: Vietnam Labor Code 2019 (Bộ luật Lao động 2019)

## License

MIT
