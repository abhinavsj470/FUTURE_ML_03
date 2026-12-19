# Resume / Candidate Screening System (NLP + ML)

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-F7931E?logo=scikitlearn&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-PhraseMatcher-09A3D5?logo=spacy&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-Preprocessing-154F5B)
![Web App](https://img.shields.io/badge/Web%20App-TalentLens%20ATS-10B981)

An explainable Machine Learning and Natural Language Processing (NLP) system that parses unstructured resumes, extracts technical skills, scores candidate-to-role alignment against a job description, identifies skill gaps, and ranks applicants for hiring teams.

Includes both a **Python NLP screening pipeline (`resume_screener.py`)** and a **self-contained, dark-mode ATS web application (`resume_screener_app.html`)**.

---

## Table of Contents

- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [How Resumes Are Scored](#how-resumes-are-scored)
- [Sample Output & Ranking Explanation](#sample-output--ranking-explanation)
- [Interactive Web App (TalentLens ATS)](#interactive-web-app-talentlens-ats)
- [Supported Datasets & Input Formats](#supported-datasets--input-formats)
- [Installation & Quickstart](#installation--quickstart)
- [CLI Reference](#cli-reference)
- [Generated Outputs](#generated-outputs)
- [Responsible AI & Limitations](#responsible-ai--limitations)
- [Future Improvements](#future-improvements)

---

## Key Features

- **Text Cleaning & Preprocessing (NLTK):** Lowercasing, URL/email removal, noise stripping, stopword filtering, and WordNet lemmatization.
- **Skill Extraction (spaCy + Regex):** Uses `spacy.matcher.PhraseMatcher` (case-insensitive via `attr="LOWER"` with `nlp.make_doc()`) paired with boundary-safe regex matching for punctuation-heavy skills like `C++` and `C#`.
- **Job Description Parsing:** Automatically extracts required skills and contextual terminology directly from raw job descriptions.
- **Hybrid Scoring Engine (Scikit-learn):** Combines weighted skill coverage with unigram + bigram TF-IDF cosine similarity.
- **Weighted Skill Prioritization:** Allows recruiters to assign higher multipliers (e.g., `2.0x` for must-have skills, `1.5x` for high-priority skills, `1.0x` for standard skills).
- **Explainable Skill Gap Analysis:** Surfaces matched skills, missing skills, critical priority gaps, fit tiers, and plain-English recruiter decision notes.
- **Multi-Format Input Support:** Screens Kaggle CSV datasets (with category filtering), directories of `.pdf` / `.txt` resumes, or built-in sample data.
- **Visual Candidate Comparison:** Generates a stacked horizontal bar chart comparing skill match vs. contextual similarity across top candidates.
- **Zero-Backend Dark-Mode ATS Web App:** Drag-and-drop PDF/TXT/CSV screening, live skill weighting, highlighted resume inspection, and a cross-candidate Skill Coverage Matrix directly in the browser.

---

## Project Structure

```text
resume-screening-system/
├── resume_screener.py          # Core NLP pipeline (spaCy + NLTK + TF-IDF + Kaggle/PDF loaders)
├── resume_screener_app.html    # Interactive 3-pane dark-mode ATS web app (TalentLens ATS)
├── requirements.txt            # Python package dependencies
├── README.md                   # Project documentation & recruiter guide
├── .gitignore                  # Excludes local datasets, virtual environments, and cache files
├── data/
│   └── Resume.csv              # Optional Kaggle Resume Dataset (not committed)
└── outputs/
    ├── ranked_candidates.csv   # Structured ranking table with scores and skill gaps
    ├── screening_report.md     # Non-technical recruiter summary briefing
    └── candidate_ranking.png   # Stacked bar chart comparing top candidates
```

---

## How Resumes Are Scored

Each candidate receives a transparent **0–100% Role Fit Score** calculated from two complementary signals:

$$\text{Final Score} = \left(0.60 \times \text{Weighted Skill Score} + 0.40 \times \text{TF-IDF Cosine Similarity}\right) \times 100$$

### 1. Weighted Skill Match (60% Weight)
- Extracts all required skills from the job description ($S_{\text{JD}}$) and each candidate resume ($S_{\text{cand}}$).
- Computes matched skills ($S_{\text{JD}} \cap S_{\text{cand}}$) and missing skills ($S_{\text{JD}} \setminus S_{\text{cand}}$).
- Applies optional role-specific weights ($w_s$, default `1.0`) so core requirements count more heavily than secondary tools:

$$\text{Weighted Skill Score} = \frac{\sum_{s \in S_{\text{matched}}} w_s}{\sum_{s \in S_{\text{JD}}} w_s}$$

### 2. TF-IDF Contextual Similarity (40% Weight)
- Vectorizes the cleaned job description and resumes using `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)`.
- Computes cosine similarity between the job description vector and each resume vector to capture project context, role terminology, and multi-word phrases beyond the fixed skill list.

### Fit Tiers

| Fit Tier | Score Range | Recruiter Action |
|---|---|---|
| **Strong Fit** | `70% – 100%` | Prioritize for immediate technical screening |
| **Moderate Fit** | `45% – 69.9%` | Review skill gaps; consider for adjacent or junior tracks |
| **Low Fit** | `0% – 44.9%` | Significant core skill mismatch for this role |

---

## Sample Output & Ranking Explanation

**Target Role:** Machine Learning Engineer  
**Priority Weights:** `python (2.0x)`, `machine learning (2.0x)`, `nlp (2.0x)`, `scikit-learn (1.5x)`, `sql (1.5x)`

| Rank | Candidate | Fit Tier | Overall Score | Skill Match | Context Similarity | Missing Skills |
|---:|---|---|---:|---:|---:|---|
| 1 | `Candidate_A` | Strong Fit | **81.4%** | 91.2% | 66.7% | machine learning |
| 2 | `Candidate_D` | Moderate Fit | **51.8%** | 61.8% | 36.9% | aws, docker, fastapi, git, scikit-learn, spacy, sql |
| 3 | `Candidate_B` | Low Fit | **34.5%** | 41.2% | 24.5% | aws, docker, fastapi, machine learning, nlp, nltk, numpy, spacy |
| 4 | `Candidate_C` | Low Fit | **22.6%** | 26.5% | 16.8% | fastapi, machine learning, nlp, nltk, numpy, pandas, scikit-learn, spacy, sql |

### Why Candidates Ranked This Way
- **#1 `Candidate_A` (Strong Fit):** Matches nearly every core and priority requirement (`Python`, `NLP`, `Scikit-learn`, `SQL`, `spaCy`, `NLTK`) alongside production deployment tools (`Docker`, `AWS`, `FastAPI`), driving both top skill coverage and high contextual similarity.
- **#2 `Candidate_D` (Moderate Fit):** Strong ML/NLP fundamentals (`Python`, `Machine Learning`, `NLP`, `NLTK`, `Pandas`, `NumPy`), but missing engineering and production deployment skills (`SQL`, `Scikit-learn`, `Docker`, `AWS`, `FastAPI`).
- **#3 `Candidate_B` (Low Fit):** Profile aligns more closely with Business Intelligence / Data Analysis (`Tableau`, `Power BI`, `Excel`) and lacks core ML and NLP frameworks.
- **#4 `Candidate_C` (Low Fit):** Strong backend Java profile (`Java`, `Docker`, `AWS`), but missing almost all Machine Learning, NLP, and data science requirements.

---

## Interactive Web App (TalentLens ATS)

Open `resume_screener_app.html` directly in any modern browser—no backend server or Python setup required.

- **3-Pane Split Workspace:**
  1. **Job Role & Intake Rail:** Switch role presets, edit the job description live, click skill chips to cycle weights (`1x` → `1.5x` → `2x`), adjust the Skill vs. TF-IDF balance slider, upload `.pdf`/`.txt`/`.csv` files, or paste resumes manually.
  2. **Candidate Pipeline:** Searchable, sortable applicant list with radial score rings and dual Skill/TF-IDF progress bars.
  3. **Live Candidate Inspector:** Displays the Fit Verdict badge, metric tiles, plain-English recruiter summary, matched/missing skill pills, and an inline keyword-highlighted resume viewer.
- **Visual Compare View:** Toggle from the top bar to view a stacked score composition chart and a cross-candidate **Skill Coverage Matrix**.
- **One-Click CSV Export:** Download the ranked shortlist directly from the browser.

---

## Supported Datasets & Input Formats

This system works seamlessly with public HR/NLP datasets or local resume files:

1. **Kaggle Resume Dataset** — [snehaanbhawal/resume-dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)
   - Contains 2,400+ resumes across 24 job categories (`INFORMATION-TECHNOLOGY`, `ENGINEERING`, `FINANCE`, `HR`, `HEALTHCARE`, etc.).
   - Expected CSV columns: `ID`, `Resume_str`, `Resume_html`, `Category` (auto-detected by `load_kaggle_dataset()`).
2. **Other Kaggle / Custom CSVs** — Any CSV containing a resume text column (`resume_str`, `resume_text`, `resume`, or `text`).
3. **Raw PDF / TXT Folders** — Drop candidate `.pdf` or `.txt` resumes into a folder and screen them in batch via `pypdf`.
4. **Built-In Demo Data** — Runs out of the box with 4 realistic sample resumes if no external dataset is provided.

---

## Installation & Quickstart

### 1. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/resume-screening-system.git
cd resume-screening-system
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

> **Note:** If `en_core_web_sm` is not installed, `resume_screener.py` automatically falls back to `spacy.blank("en")` and regex matching without crashing.

### 3. Run on Built-In Sample Resumes
```bash
python resume_screener.py
```

### 4. Screen Candidates from Kaggle `Resume.csv`
Place `Resume.csv` inside `data/` and run:
```bash
python resume_screener.py --csv data/Resume.csv --category INFORMATION-TECHNOLOGY --limit 50
```

### 5. Screen a Folder of PDF / TXT Resumes
```bash
python resume_screener.py --pdf-dir data/resumes --jd-file data/job_description.txt
```

### 6. Launch the Web Interface
Double-click `resume_screener_app.html` (or open it via VS Code Live Server).

---

## CLI Reference

| Argument | Description | Default |
|---|---|---|
| `--csv` | Path to Kaggle `Resume.csv` or custom resume CSV | `None` (uses sample data) |
| `--category` | Filter Kaggle dataset to a specific job category | `None` (all categories) |
| `--pdf-dir` | Path to a directory containing `.pdf` and/or `.txt` resumes | `None` |
| `--limit` | Maximum number of resumes to load from CSV | `50` |
| `--jd-file` | Path to a `.txt` file containing a custom job description | Built-in ML Engineer JD |
| `--out-dir` | Directory where CSV, Markdown report, and PNG chart are saved | `outputs` |

---

## Generated Outputs

Running `resume_screener.py` produces three recruiter-ready artifacts in `outputs/`:

1. **`outputs/ranked_candidates.csv`** — Full ranked table with overall score, skill match %, TF-IDF similarity %, matched skills, missing skills, and decision notes.
2. **`outputs/screening_report.md`** — Formatted Markdown summary briefing designed for non-technical HR managers.
3. **`outputs/candidate_ranking.png`** — Stacked horizontal bar chart visualizing weighted skill contribution vs. contextual TF-IDF contribution for the top 10 candidates.

---

## Responsible AI & Limitations

- **Human-in-the-Loop Decision Support:** Designed to accelerate shortlisting and highlight skill gaps—not to make autonomous rejection decisions.
- **Bias Reduction:** Strips emails, URLs, and contact metadata during preprocessing and evaluates candidates strictly on skill overlap and role-relevant text similarity.
- **Lexical Matching Limits:** Exact phrase matching and TF-IDF may under-score candidates who use non-standard synonyms (e.g., *"ML"* vs. *"Machine Learning"*).

---

## Future Improvements

- Add semantic similarity scoring using Sentence-Transformers (`all-MiniLM-L6-v2`) to capture synonyms and paraphrased experience.
- Build a skill synonym dictionary (e.g., mapping `ML` → `machine learning`, `k8s` → `kubernetes`, `sklearn` → `scikit-learn`).
- Extract years of experience and education level using custom spaCy `EntityRuler` rules.
- Package a FastAPI backend to connect `resume_screener.py` directly with `resume_screener_app.html`.

---

## License

This project is open-source and available under the [MIT License](LICENSE).
