# Resume / Candidate Screening System (NLP + ML)

An explainable Machine Learning & NLP screening system that parses unstructured resumes (PDF, TXT, or Kaggle CSV datasets), extracts technical skills, scores candidate-to-role fit, identifies skill gaps, and ranks applicants for hiring teams.

Includes both a **Python NLP pipeline (`resume_screener.py`)** and a **zero-backend dark-mode ATS Web App (`resume_screener_app.html`)**.

---

## Key Features

- **Text Preprocessing (NLTK):** Lowercasing, URL/email stripping, stopword removal, and WordNet lemmatization.
- **Skill Extraction (spaCy):** Uses `spacy.matcher.PhraseMatcher` (with boundary-safe regex support for terms like `C++` and `C#`) to parse required skills from both the Job Description and candidate resumes.
- **Hybrid Scoring Engine (Scikit-learn):** Combines **weighted skill coverage** with **unigram + bigram TF-IDF cosine similarity**.
- **Explainable Skill Gap Analysis:** Lists matched skills, missing skills, priority skill gaps, and plain-English recruiter decision notes.
- **Batch & Dataset Support:** Screens Kaggle `Resume.csv` datasets (with role category filtering) or folders of raw `.pdf`/`.txt` resumes.
- **Visual Candidate Comparison:** Exports a stacked horizontal bar chart (`candidate_ranking.png`), CSV rankings, and a Markdown recruiter report.
- **Interactive Web Interface:** Open `resume_screener_app.html` directly in any browser for live drag-and-drop PDF/CSV screening, adjustable skill weights, and a cross-candidate Skill Coverage Matrix.

---

## How Resumes Are Scored

Rather than relying on keyword counting alone, each candidate receives a transparent **0–100% Role Fit Score** using a weighted hybrid formula:

$$\text{Final Score} = \left(0.60 \times \text{Weighted Skill Score} + 0.40 \times \text{TF-IDF Cosine Similarity}\right) \times 100$$

1. **Weighted Skill Match (60%):**
   - Skills are extracted from the job description and compared against each resume.
   - Hiring managers can assign higher weights (e.g., `2.0x` for *Python*, *Machine Learning*, *NLP*; `1.5x` for *Scikit-learn*, *SQL*) so must-have qualifications carry more impact than nice-to-have tools.
   - Formula:
     $$\text{Weighted Skill Score} = \frac{\sum_{s \in \text{Matched}} w_s}{\sum_{s \in \text{JD Skills}} w_s}$$

2. **TF-IDF Contextual Similarity (40%):**
   - Resumes and the job description are vectorized into unigrams and bigrams (`ngram_range=(1, 2)`) using sublinear TF-IDF scaling.
   - Cosine similarity measures how closely a candidate's overall project experience and domain terminology align with the job description—even beyond exact skill tags.

---

## Why Certain Candidates Rank Higher (Sample Output)

For a **Machine Learning Engineer** role requiring *Python, Machine Learning, Scikit-learn, Pandas, NumPy, NLP, SQL, Git, spaCy, NLTK, Docker, AWS, FastAPI*:

| Rank | Candidate | Fit Tier | Overall Score | Skill Match | Context Similarity | Missing Skills |
|---:|---|---|---:|---:|---:|---|
| 1 | `Candidate_A` | Strong Fit | **81.4%** | 91.2% | 66.7% | machine learning (explicit phrase) |
| 2 | `Candidate_D` | Moderate Fit | **51.8%** | 61.8% | 36.9% | aws, docker, fastapi, git, scikit-learn, spacy, sql |
| 3 | `Candidate_B` | Low Fit | **34.5%** | 41.2% | 24.5% | aws, docker, fastapi, machine learning, nlp, nltk, numpy, spacy |
| 4 | `Candidate_C` | Low Fit | **22.6%** | 26.5% | 16.8% | fastapi, machine learning, nlp, nltk, numpy, pandas, scikit-learn, spacy, sql |

**Recruiter Interpretation:**
- **`Candidate_A` ranks #1** because they match nearly every priority skill (Python, NLP, Scikit-learn, SQL, spaCy, NLTK) *and* describe relevant end-to-end deployment experience (AWS, Docker, FastAPI), driving both high skill coverage and strong contextual similarity.
- **`Candidate_D` ranks #2** as a promising junior/intern profile—strong ML/NLP fundamentals, but lacking production engineering tools (`Docker`, `AWS`, `FastAPI`, `SQL`).
- **`Candidate_B` & `Candidate_C` rank lower** because their backgrounds skew toward BI analytics and Java backend engineering respectively, leaving large gaps in core ML/NLP requirements.

---

## Quickstart

### 1. Install Dependencies
```bash
git clone [https://github.com/](https://github.com/)<your-username>/resume-screening-system.git
cd resume-screening-system
pip install -r requirements.txt
python -m spacy download en_core_web_sm
