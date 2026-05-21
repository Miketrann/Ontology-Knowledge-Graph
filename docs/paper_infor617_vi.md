# Ontology-Based Knowledge Graph Approach for Legal Queries

> **Bản dịch tiếng Việt** của paper: *INFORMATICA, 2026, Vol. 37, No. 1, 159–192*
> DOI: https://doi.org/10.15388/25-INFOR617
> Tác giả: Vuong T. PHAM, Dang V. DUNG, Hung Q. NGO, Binh NGUYEN, Nhon V. DO, Ali SELAMAT, Hien D. NGUYEN

---

## Tóm tắt (Abstract)

Trong lĩnh vực pháp luật, ontology tổ chức các khái niệm pháp lý và mối quan hệ giữa chúng, trong khi knowledge graph kết nối các khái niệm này với các thực thể cụ thể trong văn bản pháp luật. Nghiên cứu này đề xuất giải pháp tích hợp ontology và knowledge graph, gọi là **mô hình Legal-Onto**, để xây dựng cơ sở tri thức của hệ thống truy vấn thông minh trong lĩnh vực pháp luật.

Mô hình Legal-Onto kết hợp ontology làm lớp khái niệm và knowledge graph làm lớp triển khai để biểu diễn nội dung văn bản pháp luật. Mô hình quan hệ này được tích hợp với cấu trúc knowledge graph để xác định quan hệ giữa các khái niệm và thực thể trích xuất từ ontology trong miền xác định.

Kết quả thực nghiệm cho thấy phương pháp này hiệu quả hơn các phương pháp NLP tiên tiến và các mô hình ngôn ngữ lớn (LLM) vốn không có tri thức chuyên ngành pháp luật.

**Từ khóa:** knowledge-based systems, knowledge graph, legal domain, information retrieval, knowledge representation.

---

## 1. Giới thiệu (Introduction)

Việc tìm hiểu và thu thập thông tin pháp luật là yếu tố quan trọng trong việc hiểu và áp dụng luật phù hợp trong bối cảnh thực tế. Tuy nhiên, các hệ thống hiện tại gặp khó khăn trong việc nhận diện sắc thái ngữ nghĩa trong tài liệu pháp luật.

**Mục tiêu nghiên cứu:** Làm thế nào để tích hợp ontology và knowledge graph nhằm cải thiện độ chính xác và hiệu quả của hệ thống truy vấn tri thức pháp luật?

**Đóng góp chính:**
- Đề xuất giải pháp thiết kế hệ thống truy vấn tri thức trong lĩnh vực pháp luật
- Xử lý giai đoạn phân tích truy vấn ngôn ngữ tự nhiên từ người dùng
- Cải tiến và mở rộng phương pháp biểu diễn tri thức
- So sánh với LLM (ChatGPT, Gemini) trên cùng dataset

---

## 2. Nghiên cứu liên quan (Related Work)

### 2.1. Phương pháp dựa trên NLP

- **TF-IDF, BM25:** So khớp thuật ngữ giữa truy vấn và tài liệu
- **Word2Vec, Doc2Vec:** Phân tích ngữ nghĩa từ/tài liệu
- **Deep learning:** CNN, RNN, Transformer
- **Pre-trained models:** BERT, RoBERTa — hiểu ngữ cảnh sâu hơn
- **Hạn chế:** Không biểu diễn được quan hệ ngữ nghĩa giữa thực thể và khái niệm trong văn bản luật

### 2.2. Mô hình ngôn ngữ lớn (LLM)

- **ChatGPT:** Giải thích thuật ngữ pháp luật, nhưng dữ liệu không cập nhật, thiếu tri thức chuyên ngành
- **Gemini:** Truy cập internet, trích xuất thông tin, nhưng không đảm bảo chính xác, trích dẫn sai vị trí
- **LLaMA:** Chỉ đưa định nghĩa, không giải quyết tình huống thực tế
- **Hạn chế chung:** Không có kho tri thức pháp luật cụ thể → câu trả lời thiếu căn cứ

### 2.3. Ontology và Knowledge Graph

- Ontology: phương pháp hiệu quả để tổ chức tri thức pháp luật
- Knowledge Graph: biểu diễn tri thức dạng quan hệ (nodes + edges)
- **Tích hợp Ontology + KG:** Giải quyết vấn đề phân mảnh dữ liệu, đảm bảo tính nhất quán
- **Hạn chế hiện có:** Chưa tối ưu hóa graph để tăng hiệu quả tìm kiếm

---

## 3. Knowledge Graph dựa trên Ontology cho biểu diễn quan hệ trong văn bản pháp luật

### 3.1. Ontology Legal-Onto

**Định nghĩa 1.** Cho văn bản pháp luật d, ontology Legal-Onto được cấu trúc:

```
K = (Conc, Rel, Rules) ⊕ (Keyphrases, Rela)
```

Trong đó:
- **(Conc, Rel, Rules)** là cấu trúc Rela-model:
  - **Conc**: tập khái niệm trong văn bản d
  - **Rel**: tập quan hệ giữa các khái niệm
  - **Rules**: tập quy tắc suy luận

- **(Keyphrases, Rela)** là knowledge graph biểu diễn quan hệ giữa cụm từ khóa

#### Cấu trúc Concept

Mỗi khái niệm c ∈ Conc có cấu trúc:

```
c := (Name, Content, InnerRul, Attrs, Keyphrases)
```

| Thành phần | Ý nghĩa | Kiểu dữ liệu |
|------------|----------|---------------|
| **Name** | Tên khái niệm trong luật | String |
| **Content** | Định nghĩa của khái niệm | String |
| **InnerRul** | Tập điều khoản liên quan | {[Điều, Khoản, Điểm]} |
| **Attrs** | Tập khái niệm con / thành phần | {c₁, c₂, ..., cq} ∈ Conc |
| **Keyphrases** | Tập cụm từ khóa liên quan | {key₁, key₂, ..., keym} |

> **Lưu ý:** Mỗi keyphrase có thể là tên của một concept khác: keyᵢ = c'.Name

#### Phân loại Relation

Mỗi quan hệ r ∈ Rel thuộc một trong ba loại:

```
Rel := R_hirer ∪ R_conc ∪ R_Phrases
```

| Loại | Ý nghĩa |
|------|---------|
| **R_hirer** | Quan hệ "has-a" và "is-a" giữa các concepts |
| **R_conc** | Quan hệ giữa concepts (a-part-of, và các quan hệ nhị nguyên khác) |
| **R_Phrases** | Quan hệ giữa keyphrases trong văn bản |

#### Các loại Fact

| Loại | Dạng | Ý nghĩa |
|------|------|---------|
| 1 | [< r > is < character >] | Đặc tính của relation |
| 2 | [< c₁ >< r >< c₂ >] | Liên kết giữa concepts |
| 3 | [< c >< r >< key >] | Quan hệ concept-keyphrase hoặc keyphrase-keyphrase |

#### Quy tắc suy luận (Rules)

```
rul: {f₁, f₂, ..., fₘ} → {g₁, g₂, ..., gₙ}
```

Trong đó {f₁,...,fₘ} là giả thiết và {g₁,...,gₙ} là kết luận.

### 3.2. Knowledge Graph dựa trên Ontology

**Định nghĩa 2.** Cấu trúc knowledge graph biểu diễn quan hệ giữa keyphrases:

```
(Keyphrases, Rela, weight)
```

Trong đó:

**Keyphrases** (cải tiến):

```
Keyphrases := K₁ ∪ K₂
```

- K₁ = {c.Names | c ∈ Conc} — tên các concepts
- K₂ = tập cụm từ khóa của văn bản d

**Rela** (hai loại quan hệ):

```
Rela := E₁ ∪ E₂
```

- **E₁** = {r(c₁, c₂) | r ∈ Rel, c₁, c₂ ∈ Conc} — quan hệ giữa concepts
- **E₂** = {(k₁, k₂) | k₁, k₂ xuất hiện trong cùng Điều} — quan hệ đồng xuất hiện

**weight:** Hàm tính TF-IDF cho mỗi keyphrase:

```
weight: Keyphrases → ℝ × ℝ
```

#### Công thức TF-IDF

**Term Frequency:**

```
TF(k, d) := c + (1 - c) · n_{k,d} / max{n_{k',d} | k' ∈ Keyphrases}     (4)
```

- n_{k,d}: số lần xuất hiện của keyphrase k trong document d
- c ∈ [0, 1]: tham số (giá trị tối thiểu cho mọi keyphrase)

**Inverse Document Frequency:**

```
IDF(k, d) := log( card(∪_{a∈Article(d)} Phrase(a)) / (1 + card(M)) )       (5)
```

- Article(d): tập các Điều của văn bản d
- Phrase(a): tập keyphrases của Điều a
- M := {a ∈ Article(d) | k ∈ Phrase(a)} — tập Điều chứa keyphrase k

---

## 4. Truy vấn pháp luật trên Knowledge Graph

### 4.1. Vấn đề Knowledge Graph và truy vấn pháp luật

Kiến trúc hệ thống tìm kiếm thông minh pháp luật gồm 2 loại người dùng:

**(a) Knowledge Engineers (Kỹ sư tri thức):**
- Kiểm tra tri thức đã tổ chức
- Cập nhật cơ sở tri thức
- Là luật sư, tư vấn pháp luật, chuyên gia lĩnh vực
- Trích xuất bán tự động, có kiểm soát và xác nhận

**(b) End-users (Người dùng cuối):**
- Nhập truy vấn → hệ thống phân tích ngữ nghĩa
- So khớp với cơ sở tri thức → trả kết quả

**Quy trình khi end-user nhập truy vấn:**
1. Module QA trích xuất entities và relations dựa trên concepts/relations trong ontology
2. PhoBERT + VnCoreNLP hỗ trợ quá trình trích xuất
3. Tạo graph biểu diễn ý nghĩa truy vấn
4. Tối ưu hóa graph để giảm độ phức tạp
5. So khớp graph truy vấn với cơ sở tri thức → trả kết quả

**Hai vấn đề chính cần giải quyết:**

- **Problem 1: Tối ưu hóa knowledge graph** — Giảm quan hệ trên graph → tăng hiệu suất tìm kiếm
- **Problem 2: Tìm kiếm trên miền tri thức** — Biểu diễn truy vấn dạng graph → so khớp ngữ nghĩa → suy luận

### 4.2. Xây dựng Knowledge Graph pháp luật

**Quy trình xây dựng:**
1. Thu thập và tiền xử lý dữ liệu (loại nhiễu, chuẩn hóa)
2. Trích xuất cụm từ khóa từ văn bản pháp luật
3. Phân loại từ khóa → xây dựng Conc, Rel, Rules → hình thành ontology

**Dựa trên ontology, tiếp tục:**
1. Trích xuất cụm từ khóa dựa trên ontology (keyphrases gắn với concepts/relations)
2. Hỗ trợ NLP: VnCoreNLP để tăng độ chính xác
3. Ánh xạ vào knowledge graph: keyphrases → nodes, relations → edges

**Kết quả:** Knowledge triples dạng (Subject, Relation, Object), mỗi triple biểu diễn quan hệ có hướng.

### 4.3. Tối ưu hóa Knowledge Graph (Algorithm 1)

**Mục tiêu:** Loại bỏ quan hệ vô nghĩa và gộp quan hệ tương đương → giảm kích thước và độ phức tạp.

#### Algorithm 1: Optimizing the knowledge graph

**Stage 1: Xác định triples vô nghĩa**

```
Step 1.1: Tính TF, IDF của triple k
  Với mỗi triple k trong document d:
    + Tính TF(k, d) theo công thức (4)
    + Tính IDF(k, d) theo công thức (5)

Step 1.2: Đánh giá ý nghĩa
  Nếu TF(k,d) * IDF(k,d) ≤ α → đánh dấu k là vô nghĩa
  (α = 0.15, xác định qua thực nghiệm trên Luật Giao thông)

Step 1.3: Knowledge engineer xác nhận trước khi xóa
```

**Stage 2: Tối ưu quan hệ tương đương**

```
Step 2.1: Kiểm tra từ điển đồng nghĩa LDOCE tiếng Việt
  Nếu 2 cụm từ thuộc cùng trường giá trị → coi là tương đương

Step 2.2: Tính cosine similarity (dùng PhoBERT)
  Nếu similar(k₁, k₂) ≥ β → k₁ và k₂ tương đương ngữ nghĩa
  (β = 0.6, xác định qua thực nghiệm)
```

> **Ví dụ từ tương đương:** "tuân thủ" và "chấp hành", "lái" và "điều khiển"

### 4.4. Tìm kiếm trên miền tri thức pháp luật (Algorithm 2)

**Input:** Knowledge graph biểu diễn ý nghĩa truy vấn q
**Output:** Nội dung trong Knowledge base K phù hợp

#### Algorithm 2: Finding relevant knowledge

**Step 1: Phân rã đồ thị câu hỏi (Star Decomposition)**

- Đồ thị câu hỏi gồm nhiều triples, có nhiều loại subject
- Phân rã thành **star graphs** (Casillas et al., 2013): mỗi star = triples chia sẻ cùng subject
- Ví dụ: "Xe mô tô có bằng lái hết hạn bị phạt gì?" → 2 stars:
  - Star 1: triples về "lái xe mô tô có bằng lái"
  - Star 2: triples về "bằng lái hết hạn"

**Step 2: Tìm tri thức khớp từng star graph**

```
Cho S là tập star graphs tạo ở Step 1.
Với mỗi relation k trong Rel(S):
  - Tìm mọi relation k' trong K.Rel sao cho similar(k', k) ≥ β
  - Ghi nhận ID_k = tập ID values của k'
End for;
```

**Lưu ý quan trọng:**
- Nếu có quan hệ **"is-a"** giữa thành phần trong graph câu hỏi và graph tri thức → **tự động chấp nhận**
- Nếu thành phần triple bị thiếu (ký hiệu `*`) → matching dựa trên **các thành phần còn lại**

**Step 3: Lấy giao tập kết quả**

```
Res := ∩_{k ∈ Rel(S)} ID_k                                                (6)
```

Tập ID thu được = câu trả lời cho câu hỏi q.

### 4.5. Ưu điểm của tích hợp Legal-Onto và Knowledge Graph

1. **Tổ chức ngữ nghĩa rõ ràng:** Concepts + Relations + Rules → lưu trữ và xử lý dễ dàng
2. **Hỗ trợ suy luận:** Rules cho phép suy diễn từ thông tin có sẵn
3. **Dễ mở rộng/cập nhật:** Thêm/sửa tri thức mà không cần xây lại từ đầu
4. **Tích hợp đa nguồn:** KG kết hợp dữ liệu từ luật, nghị định, thông tư
5. **Trả lời câu hỏi phức tạp:** Quét mạng lưới tri thức có cấu trúc → kết quả chính xác

---

## 5. Kết quả thực nghiệm

### 5.1. Thử nghiệm trên Luật Giao thông Việt Nam

**Dataset:**
- 36 Điều, 306 Khoản, 762 Điểm (Luật Giao thông đường bộ)
- 90 khái niệm (concepts)
- 49 quan hệ (relations)
- 616 nodes
- 1,239 relations/edges trên graph

**Mật độ:** 1,239 edges / 36 Điều = **34.4 edges/Điều**

### 5.2. Đánh giá độ chính xác

| Loại | Ý nghĩa | Số lượng | Đúng | Accuracy |
|------|----------|----------|------|----------|
| 1 | Định nghĩa khái niệm | 30 | 24 | 80.0% |
| 2 | Vi phạm biển báo, tín hiệu | 47 | 37 | 78.7% |
| 3 | Vi phạm an toàn cá nhân | 48 | 40 | **83.3%** |
| 4 | Vi phạm đỗ xe, lùi xe | 22 | 17 | 77.3% |
| 5 | Vi phạm giấy tờ xe | 24 | 21 | 87.5% |
| 6 | Vi phạm chất cấm | 14 | 13 | **92.8%** |
| 7 | Cản trở giao thông | 16 | 14 | 87.5% |
| **Tổng** | | **201** | **166** | **82.6%** |

### 5.3. So sánh với phương pháp NLP

**Metric: TopK@acc** — tỷ lệ câu hỏi có labels hoàn toàn đúng trong Top K documents.

```
TopK@acc = (1/n) × Σ { 1 nếu l_q ⊆ L_k, 0 ngược lại }
```

| Phương pháp | Top5@acc | Top10@acc | Top20@acc | Top50@acc |
|-------------|----------|-----------|-----------|-----------|
| TF-IDF | 0.042 | 0.084 | 0.153 | 0.393 |
| BM25 | 0.037 | 0.079 | 0.169 | 0.321 |
| TIWS | 0.058 | 0.079 | 0.147 | 0.367 |
| TPS (PhoBERT) | 0.441 | 0.500 | 0.563 | 0.688 |
| **Proposed method** | **0.561** | **0.603** | **0.645** | **0.671** |

### 5.4. So sánh với LLM

| Tiêu chí | ChatGPT 4o | Gemini 2.5 | Hệ thống đề xuất |
|----------|------------|------------|------------------|
| **Accuracy** | Không cung cấp số liệu chính xác, chỉ tư vấn chung | Truy cập internet, có số liệu nhưng trích dẫn sai vị trí | 82.6%, có căn cứ rõ ràng từ văn bản |
| **Suitability** | Phù hợp nội dung nhưng không cụ thể | Phân tích tốt nhưng thiếu tổ chức tri thức | Tri thức tích hợp từ nhiều nguồn, có cấu trúc |
| **Usability** | Hiểu ngôn ngữ tự nhiên tốt, nhưng không trích dẫn | Cập nhật nhưng trích dẫn sai | Tham chiếu nguồn gốc, đáng tin cậy |

---

## 6. Kết luận và hướng phát triển

### Kết luận

- Phương pháp hiệu quả với các loại truy vấn phổ biến trong thực tế
- Tốt hơn ChatGPT về accuracy và suitability (có cơ sở tri thức chuyên ngành)
- Tốt hơn Gemini trong việc kết hợp thông tin từ nhiều văn bản
- Xây dựng cơ sở tri thức là thách thức lớn (tốn thời gian, cần chuyên gia)

### Hạn chế

- Chuyển sang miền mới cần chuyên gia lĩnh vực đó
- Chuyển sang ngôn ngữ khác cần thay PhoBERT/VnCoreNLP
- Phương pháp graph matching hiện tại chỉ xử lý câu hỏi đơn lẻ
- Chưa xử lý được truy vấn pháp luật phức tạp (quy định chồng lấn)

### Hướng phát triển

1. Tự động hóa xây dựng cơ sở tri thức từ dữ liệu lớn
2. Nâng cao NLP cho phân tích entities/relations chính xác hơn
3. Mở rộng sang nhiều lĩnh vực pháp luật
4. Tích hợp cơ chế học liên tục (continuous learning) từ tương tác người dùng

---

## PHỤ LỤC A: So sánh Implementation hiện tại với Paper

### A.1. Tổng quan sai lệch

| Yếu tố | Paper | Dự án hiện tại | Tác động |
|---------|-------|----------------|----------|
| **Miền áp dụng** | Luật Giao thông (36 Điều) | Bộ luật Lao động (220 Điều) | Phức tạp hơn 6x |
| **NLP tool** | PhoBERT + VnCoreNLP | GPT-4o-mini | Khác biệt cách extract |
| **Keyphrase extraction** | Dependency parsing → keyphrases ngắn (1-2 từ) | LLM trực tiếp → phrases dài (5-10 từ) | TF-IDF không hoạt động |
| **Mật độ KG** | 34.4 edges/Điều | 7.5 edges/Điều | Intersection kém hiệu quả |
| **Embedding** | PhoBERT (Vietnamese-specific) | OpenAI text-embedding-3-small | Ngưỡng β khác nhau |
| **Evaluation** | 201 câu, accuracy 82.6% | 28 câu, accuracy 67.9% | Không so sánh trực tiếp được |

### A.2. Nguyên nhân Metric không tăng

**1. Keyphrases quá dài và unique (root cause chính)**

Paper dùng PhoBERT dependency parsing → extract SHORT keyphrases (1-2 từ) như "xe mô tô", "nồng độ cồn", "mức phạt". Các keyphrases này LẶP LẠI nhiều lần qua nhiều Điều → TF-IDF filter hoạt động hiệu quả (loại được keyphrases chung chung).

Dự án dùng GPT-4o-mini → extract LONG phrases (5-10 từ) như "người lao động khi đơn phương chấm dứt hợp đồng lao động trái pháp luật". Các phrases này gần như UNIQUE → TF-IDF score cao đều → không filter được gì.

**2. Mật độ KG thấp → Intersection không discriminative**

Paper: 1,239 edges / 36 articles = 34.4 edges/article. Với mật độ cao, intersection giữa các edges cho kết quả chính xác (chỉ 1-2 articles match all edges).

Dự án: 1,637 edges / 220 articles = 7.5 edges/article. Với mật độ thấp, intersection thường quá rộng (nhiều articles) hoặc rỗng (không có article nào match tất cả edges).

**3. Semantic gap giữa Query và KG**

Query dùng ngôn ngữ hàng ngày ("cam kết không làm đối thủ"), nhưng KG chứa thuật ngữ pháp lý ("bảo vệ bí mật kinh doanh"). OpenAI embeddings không đủ nhạy cho Vietnamese domain-specific terminology.

**4. Algorithm 2 designed cho keyphrase-level matching**

Paper's Algorithm 2 match từng RELATION (edge) riêng biệt, mỗi edge chứa keyphrases ngắn → matching chính xác.
Dự án match trên FULL TRIPLE PHRASES → match quá rộng hoặc quá hẹp.

### A.3. Những gì ĐÃ ĐÚNG theo paper

| Thành phần | Trạng thái | Ghi chú |
|------------|------------|---------|
| Ontology structure (Conc, Rel) | ✅ Đúng | 25 relations, concepts đầy đủ |
| Knowledge Graph (E₁ triples) | ✅ Có | 1,637 E₁ triples |
| E₂ co-occurrence edges | ✅ Có | 1,060 concept-level edges |
| TF-IDF formula (4)(5) | ✅ Implement đúng | Nhưng không hiệu quả với GPT data |
| Algorithm 1 Stage 1 (TF-IDF filter) | ✅ Implement đúng | Không filter được vì phrases unique |
| Algorithm 1 Stage 2 (merge equivalent) | ✅ Implement (normalize) | Chỉ merge 10 triples |
| Algorithm 2 Step 1 (Star decomposition) | ✅ Có | question_processor.py |
| Algorithm 2 Step 2 (Edge matching) | ✅ Implement | Dùng embeddings thay PhoBERT |
| Algorithm 2 Step 3 (Intersection) | ✅ Implement | Với fallback to union |
| is-a transitivity | ✅ Implement | 242 is-a relationships |
| Relation type classification | ✅ Có | R_hirer, R_conc, R_Phrases |

### A.4. Những gì CẦN CẢI THIỆN

| # | Cải thiện | Độ ưu tiên | Effort | Expected Impact |
|---|-----------|------------|--------|-----------------|
| 1 | **Tăng mật độ KG**: Re-extract triples với constraint "short keyphrases" | Cao | Lớn | +10-15% accuracy |
| 2 | **PhoBERT embeddings**: Thay OpenAI bằng PhoBERT cho Vietnamese | Trung bình | Trung bình | +5% (better similarity) |
| 3 | **Synonym dictionary**: Thêm bước check từ điển đồng nghĩa VN trước cosine | Trung bình | Nhỏ | +3-5% (semantic gap) |
| 4 | **Rules/Inference**: Implement deductive rules cho complex queries | Thấp | Lớn | Handle multi-hop |
| 5 | **Knowledge Engineer verification**: Expert review triples | Cao | Lớn | +quality |
| 6 | **Re-extract with shorter keyphrases**: Prompt GPT to output max 3-word entities | **Cao** | Trung bình | **+10%** |

### A.5. Kết luận phân tích

Hệ thống hiện tại **ĐÚNG KIẾN TRÚC** theo paper nhưng **KHÁC DỮ LIỆU** do dùng GPT thay PhoBERT. Đây là trade-off có chủ đích (GPT đơn giản hơn, hiểu ngữ cảnh tốt hơn, ít noise) nhưng dẫn đến metric thấp hơn paper vì:

1. TF-IDF optimization vô dụng (P0 → 0 triples filtered)
2. Intersection quá rộng (low density)
3. Semantic gap (Vietnamese terminology)

**Hướng đi tốt nhất để tăng accuracy:** Re-extract triples với constraint "subject/object phải là keyphrase ngắn (1-3 từ)" — giữ GPT nhưng output giống PhoBERT style.
