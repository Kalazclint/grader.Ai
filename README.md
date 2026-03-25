# Statistics Grader AI

RAG-powered assignment grader for the *The Statistical Sleuth* course, using OpenAI GPT-4o and ChromaDB.

## Architecture

```
Textbook PDF → Docling/PyMuPDF → Chunker → OpenAI Embeddings → ChromaDB
                                                                     ↓
Rubric PDF → GPT-4o extraction → RubricCriterion objects          Retriever (multi-query + MMR)
                                                                     ↓
Student Script PDF → text extraction → answer segmentation → RAGGrader → GradeReport
                                                                               ↓
Ground Truth JSONs ────────────────────────────────────────────── GradeEvaluator → Metrics
```

## Setup

### 1. Install dependencies
```bash
python3 -m pip install -r requirements.txt
```

> **Docling** (optional, for better table/layout detection) is a large install (~2GB):
> ```bash
> python3 -m pip install docling
> ```

### 2. Configure API key
```bash
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY
```

### 3. Ingest the textbook (one-time, ~10 min with PyMuPDF)
```bash
python3 scripts/ingest_textbook.py --parser pymupdf
```

### 4. Launch the UI
```bash
python3 -m streamlit run app.py
```

---

## Usage

### Streamlit UI (recommended)
Navigate to `http://localhost:8501` and use the 4 pages:

| Page | Purpose |
|------|---------|
| **Ingest Textbook** | Parse PDF → embed → store in ChromaDB |
| **Manage Rubrics** | Upload rubric files; GPT extracts criteria |
| **Grade Scripts** | Upload student PDFs; get scored reports |
| **Evaluation** | Compare RAG grades vs your ground truth |

### CLI
```bash
# Ingest textbook
python3 scripts/ingest_textbook.py --parser pymupdf --force-reingest

# Batch grade a folder of student scripts
python3 scripts/batch_grade.py \
  --rubric data/rubrics/hw3_rubric.pdf \
  --scripts data/scripts/hw3/ \
  --output data/outputs/hw3_grades/ \
  --chapter 3
```

---

## Ground Truth Format

Each ground truth grade report should be a JSON file matching this schema:
```json
{
  "student_id": "12345",
  "assignment_name": "Homework 3",
  "total_score": 24.5,
  "max_total": 30,
  "criterion_grades": [
    {
      "criterion_name": "Hypothesis Statement",
      "score_awarded": 9,
      "max_points": 10,
      "justification": "...",
      "textbook_reference": "..."
    }
  ]
}
```

Place ground truth files in `data/ground_truth/` or upload them on the Evaluation page.

---

## Evaluation Metrics

| Metric | Meaning |
|--------|---------|
| Cohen's Kappa (linear) | Agreement corrected for chance. >0.6 = substantial. |
| RMSE | Root mean squared error in points |
| MAE | Mean absolute error in points |
| Pearson r | Linear correlation between RAG and human scores |
| Agreement within N pts | % of scores within N points of human grade |
| Score Bias | Mean(RAG − Human): positive = RAG grades higher |

---

## Project Structure

```
Grader_app/
├── app.py                   # Streamlit entry point
├── pages/                   # Streamlit multi-page UI
│   ├── 1_Ingest_Textbook.py
│   ├── 2_Manage_Rubrics.py
│   ├── 3_Grade_Scripts.py
│   └── 4_Evaluation.py
├── config/settings.py       # Pydantic settings (reads .env)
├── ingestion/
│   ├── pdf_parser.py        # Docling + PyMuPDF parsing
│   ├── chunker.py           # Hybrid semantic + sliding-window chunking
│   └── embedder.py          # OpenAI embeddings with caching
├── vectorstore/
│   ├── chroma_store.py      # ChromaDB wrapper
│   └── retriever.py         # Multi-query + MMR retrieval
├── grading/
│   ├── prompts.py           # All prompt templates
│   ├── rubric_parser.py     # Rubric extraction via GPT
│   ├── script_parser.py     # Student script text extraction
│   └── grader.py            # Core RAG grading pipeline
├── evaluation/
│   ├── metrics.py           # Cohen's Kappa, RMSE, MAE, Pearson r
│   └── evaluator.py         # Batch evaluation against ground truth
├── scripts/
│   ├── ingest_textbook.py   # CLI ingestion script
│   └── batch_grade.py       # CLI batch grading script
├── tests/                   # pytest test suite
└── data/
    ├── textbook/            # statistical_sleuth.pdf
    ├── rubrics/             # uploaded rubrics + index JSON
    ├── scripts/             # student submission files
    ├── ground_truth/        # pre-graded reference JSON reports
    └── outputs/             # generated grade reports
```

---

## Tuning Tips

- **Low kappa (<0.6)**: Edit `grading/prompts.py` — usually a grading strictness or rubric clarity issue
- **Wrong chapters retrieved**: Use the "Chapter hint" field to focus retrieval
- **Slow ingestion**: Use `--parser pymupdf` (minutes) vs Docling (45–90 min)
- **High cost**: Reduce `RETRIEVAL_TOP_K` in `.env` or disable answer segmentation
