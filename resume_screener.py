import argparse
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- NLTK Setup (Stopwords + Lemmatization with graceful fallback) ---
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    for pkg, path in [("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)

    STOP_WORDS = set(stopwords.words("english"))
    LEMMATIZER = WordNetLemmatizer()
except Exception:
    STOP_WORDS = {
        "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "of",
        "with", "by", "from", "is", "are", "was", "were", "be", "been", "as",
    }
    LEMMATIZER = None

# --- spaCy Setup (PhraseMatcher with blank-model & regex fallback) ---
try:
    import spacy
    from spacy.matcher import PhraseMatcher

    try:
        NLP = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    except OSError:
        NLP = spacy.blank("en")
except ImportError:
    NLP = None
    PhraseMatcher = None

# --- PDF Reader Setup ---
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


SKILL_BANK = {
    "python", "java", "c++", "c#", "sql", "r", "javascript", "typescript",
    "html", "css", "machine learning", "deep learning", "nlp",
    "natural language processing", "computer vision", "data analysis",
    "data visualization", "statistics", "scikit-learn", "tensorflow",
    "pytorch", "keras", "pandas", "numpy", "matplotlib", "seaborn",
    "spacy", "nltk", "huggingface", "transformers", "llm", "flask",
    "fastapi", "django", "streamlit", "git", "github", "docker",
    "kubernetes", "aws", "azure", "gcp", "tableau", "power bi", "excel",
    "spark", "hadoop", "airflow", "rest api", "mongodb", "postgresql",
    "mysql", "linux", "agile", "scrum", "ci/cd",
}


class SkillExtractor:
    """Extracts skills using spaCy PhraseMatcher, falling back to regex if unavailable."""

    def __init__(self, skill_bank: set = SKILL_BANK):
        self.skill_bank = {s.lower().strip() for s in skill_bank}
        self.matcher = None

        if NLP is not None and PhraseMatcher is not None:
            self.matcher = PhraseMatcher(NLP.vocab, attr="LOWER")
            patterns = [NLP.make_doc(skill) for skill in self.skill_bank]
            self.matcher.add("SKILLS", patterns)

    def extract(self, text: str) -> set:
        raw_text = str(text)
        found = set()

        if self.matcher is not None:
            doc = NLP.make_doc(raw_text)
            for _, start, end in self.matcher(doc):
                found.add(doc[start:end].text.lower())

        # Supplement with boundary-safe regex (handles punctuation-heavy skills like C++, C#)
        text_lower = raw_text.lower()
        for skill in self.skill_bank:
            if skill not in found:
                pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"
                if re.search(pattern, text_lower):
                    found.add(skill)

        return found


def clean_text(text: str) -> str:
    """Normalize text, strip URLs/emails, remove stopwords, and lemmatize tokens."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    tokens = []
    for token in text.split():
        if token not in STOP_WORDS and len(token) > 1:
            tokens.append(LEMMATIZER.lemmatize(token) if LEMMATIZER else token)
    return " ".join(tokens)


def read_pdf(file_path: str) -> str:
    if PdfReader is None:
        raise ImportError("Install pypdf to read PDF resumes: pip install pypdf")
    reader = PdfReader(file_path)
    return " ".join(page.extract_text() or "" for page in reader.pages)


def load_pdf_folder(folder_path: str) -> pd.DataFrame:
    """Load all .pdf and .txt resumes from a directory."""
    records = []
    for path in sorted(Path(folder_path).glob("*")):
        if path.suffix.lower() == ".pdf":
            text = read_pdf(str(path))
        elif path.suffix.lower() == ".txt":
            text = path.read_text(encoding="utf-8", errors="ignore")
        else:
            continue
        records.append({"candidate_id": path.stem, "category": "Uploaded", "resume_text": text})

    if not records:
        raise ValueError(f"No .pdf or .txt files found in: {folder_path}")
    return pd.DataFrame(records)


def load_kaggle_dataset(csv_path: str, category: str = None, limit: int = 50) -> pd.DataFrame:
    """
    Load Kaggle Resume.csv (snehaanbhawal/resume-dataset) or any similar resume CSV.
    Automatically detects ID, text, and category columns.
    """
    df = pd.read_csv(csv_path)
    cols_lower = {c.lower(): c for c in df.columns}

    text_col = next(
        (cols_lower[k] for k in ["resume_str", "resume_text", "resume", "text"] if k in cols_lower),
        None,
    )
    if text_col is None:
        raise ValueError(f"Could not find a resume text column in {list(df.columns)}")

    id_col = next((cols_lower[k] for k in ["id", "candidate_id", "name"] if k in cols_lower), None)
    cat_col = next((cols_lower[k] for k in ["category", "job_role", "role"] if k in cols_lower), None)

    if category and cat_col:
        mask = df[cat_col].astype(str).str.lower() == category.lower()
        filtered = df[mask]
        if filtered.empty:
            available = sorted(df[cat_col].dropna().unique().tolist())
            raise ValueError(f"Category '{category}' not found. Available categories: {available}")
        df = filtered

    df = df.dropna(subset=[text_col]).head(limit).reset_index(drop=True)

    return pd.DataFrame({
        "candidate_id": (
            df[id_col].astype(str).apply(lambda x: f"Candidate_{x}")
            if id_col else [f"Candidate_{i + 1}" for i in range(len(df))]
        ),
        "category": df[cat_col].astype(str) if cat_col else "General",
        "resume_text": df[text_col].astype(str),
    })


def build_explanation(fit_tier: str, matched: list, missing: list, must_have_missing: list) -> str:
    """Generate a concise, recruiter-friendly explanation for a candidate's ranking."""
    strength = f"Matches {len(matched)} required skills ({', '.join(matched[:5])})" if matched else "No core required skills matched"
    if len(matched) > 5:
        strength += f" +{len(matched) - 5} more"

    if not missing:
        gap = "Covers 100% of listed job requirements."
    elif must_have_missing:
        gap = f"Critical gap in priority skills: {', '.join(must_have_missing)}."
    else:
        gap = f"Missing secondary skills: {', '.join(missing[:4])}."

    return f"[{fit_tier}] {strength}. {gap}"


def screen_resumes(
    resumes_df: pd.DataFrame,
    job_description: str,
    skill_weights: dict = None,
    tfidf_weight: float = 0.4,
    skill_weight: float = 0.6,
) -> tuple[pd.DataFrame, list]:
    """Screen, score, rank, and explain candidate resumes against a job description."""
    skill_weights = {k.lower(): v for k, v in (skill_weights or {}).items()}
    total_blend = (tfidf_weight + skill_weight) or 1.0
    tfidf_weight /= total_blend
    skill_weight /= total_blend

    resumes_df = resumes_df.reset_index(drop=True)
    extractor = SkillExtractor(SKILL_BANK | set(skill_weights.keys()))

    jd_clean = clean_text(job_description)
    jd_skills = extractor.extract(job_description)
    cleaned_resumes = resumes_df["resume_text"].apply(clean_text).tolist()

    # TF-IDF Cosine Similarity (Unigrams + Bigrams)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    tfidf_matrix = vectorizer.fit_transform([jd_clean] + cleaned_resumes)
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    total_jd_weight = sum(skill_weights.get(s, 1.0) for s in jd_skills) or 1.0
    results = []

    for idx, row in resumes_df.iterrows():
        cand_skills = extractor.extract(row["resume_text"])
        matched = sorted(jd_skills & cand_skills)
        missing = sorted(jd_skills - cand_skills)
        must_have_missing = [s for s in missing if skill_weights.get(s, 1.0) > 1.0]

        matched_weight = sum(skill_weights.get(s, 1.0) for s in matched)
        skill_score = (matched_weight / total_jd_weight) if jd_skills else 0.0
        text_sim = float(similarities[idx])

        skill_contrib = skill_weight * skill_score * 100
        tfidf_contrib = tfidf_weight * text_sim * 100
        final_score = skill_contrib + tfidf_contrib

        fit_tier = (
            "Strong Fit" if final_score >= 70
            else "Moderate Fit" if final_score >= 45
            else "Low Fit"
        )

        results.append({
            "candidate_id": row["candidate_id"],
            "category": row.get("category", "General"),
            "fit_tier": fit_tier,
            "final_score_%": round(final_score, 2),
            "skill_match_%": round(skill_score * 100, 2),
            "tfidf_similarity_%": round(text_sim * 100, 2),
            "skill_contrib_%": round(skill_contrib, 2),
            "tfidf_contrib_%": round(tfidf_contrib, 2),
            "matched_skills": ", ".join(matched) if matched else "None",
            "missing_skills": ", ".join(missing) if missing else "None",
            "explanation": build_explanation(fit_tier, matched, missing, must_have_missing),
        })

    ranked_df = pd.DataFrame(results).sort_values(
        by=["final_score_%", "skill_match_%"], ascending=False
    ).reset_index(drop=True)
    ranked_df.insert(0, "rank", range(1, len(ranked_df) + 1))
    return ranked_df, sorted(jd_skills)


def plot_rankings(ranked_df: pd.DataFrame, output_path: str = "outputs/candidate_ranking.png"):
    """Save a stacked horizontal bar chart comparing skill vs. contextual similarity scores."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    top = ranked_df.head(10).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(top["candidate_id"], top["skill_contrib_%"], label="Weighted Skill Match", color="#10b981")
    ax.barh(
        top["candidate_id"],
        top["tfidf_contrib_%"],
        left=top["skill_contrib_%"],
        label="TF-IDF Context Similarity",
        color="#3b82f6",
    )

    for i, total in enumerate(top["final_score_%"]):
        ax.text(total + 1.2, i, f"{total:.1f}%", va="center", fontsize=9, fontweight="bold")

    ax.set_xlabel("Overall Role Fit Score (%)")
    ax.set_title("Top Candidates — Role Fit Breakdown")
    ax.set_xlim(0, 110)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def export_recruiter_report(
    ranked_df: pd.DataFrame,
    jd_skills: list,
    output_path: str = "outputs/screening_report.md",
):
    """Write a non-technical Markdown briefing for HR/recruiters."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    lines = [
        "# Automated Candidate Screening Report",
        "",
        f"**Candidates Screened:** {len(ranked_df)}  ",
        f"**Required Skills Parsed from JD ({len(jd_skills)}):** {', '.join(jd_skills)}",
        "",
        "## Top Shortlisted Candidates",
        "",
        "| Rank | Candidate | Fit Tier | Overall Score | Skill Match | Context Similarity | Missing Skills |",
        "|---:|---|---|---:|---:|---:|---|",
    ]
    for _, r in ranked_df.head(10).iterrows():
        lines.append(
            f"| {r['rank']} | {r['candidate_id']} | {r['fit_tier']} | "
            f"**{r['final_score_%']}%** | {r['skill_match_%']}% | "
            f"{r['tfidf_similarity_%']}% | {r['missing_skills']} |"
        )

    lines.extend(["", "## Recruiter Decision Notes", ""])
    for _, r in ranked_df.head(5).iterrows():
        lines.append(f"- **#{r['rank']} {r['candidate_id']} ({r['final_score_%']}%):** {r['explanation']}")

    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def get_sample_resumes() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "candidate_id": "Candidate_A",
            "category": "ML Engineer",
            "resume_text": (
                "ML Engineer experienced in Python, Scikit-learn, Pandas, NumPy, "
                "NLP, spaCy, NLTK, SQL, Git, and Docker. Built text classification "
                "and resume screening models deployed on AWS with FastAPI."
            ),
        },
        {
            "candidate_id": "Candidate_B",
            "category": "Data Analyst",
            "resume_text": (
                "Data Analyst skilled in Python, Pandas, SQL, Excel, Tableau, "
                "Power BI, and data visualization. Basic exposure to Scikit-learn and Git."
            ),
        },
        {
            "candidate_id": "Candidate_C",
            "category": "Backend Dev",
            "resume_text": (
                "Backend Developer proficient in Java, Spring, MySQL, REST API, "
                "Docker, AWS, and Git. Familiar with Python scripting."
            ),
        },
        {
            "candidate_id": "Candidate_D",
            "category": "AI Intern",
            "resume_text": (
                "AI Intern working with Python, Machine Learning, Deep Learning, "
                "PyTorch, NLP, NLTK, Pandas, NumPy, and GitHub."
            ),
        },
    ])


def main():
    parser = argparse.ArgumentParser(description="ML Resume / Candidate Screening System")
    parser.add_argument("--csv", type=str, help="Path to Kaggle Resume.csv dataset")
    parser.add_argument("--category", type=str, help="Optional Kaggle category filter (e.g., INFORMATION-TECHNOLOGY)")
    parser.add_argument("--pdf-dir", type=str, help="Directory of .pdf/.txt resumes to screen")
    parser.add_argument("--limit", type=int, default=50, help="Max resumes to load from CSV (default: 50)")
    parser.add_argument("--jd-file", type=str, help="Path to a .txt file containing the job description")
    parser.add_argument("--out-dir", type=str, default="outputs", help="Output folder (default: outputs)")
    args = parser.parse_args()

    default_jd = (
        "We are hiring a Machine Learning Engineer with strong skills in Python, "
        "Machine Learning, Scikit-learn, Pandas, NumPy, NLP, SQL, and Git. "
        "Experience with spaCy, NLTK, Docker, AWS, and FastAPI is a strong plus."
    )
    job_description = Path(args.jd_file).read_text(encoding="utf-8") if args.jd_file else default_jd

    must_have_weights = {
        "python": 2.0,
        "machine learning": 2.0,
        "nlp": 2.0,
        "scikit-learn": 1.5,
        "sql": 1.5,
    }

    if args.csv:
        resumes_df = load_kaggle_dataset(args.csv, category=args.category, limit=args.limit)
    elif args.pdf_dir:
        resumes_df = load_pdf_folder(args.pdf_dir)
    else:
        resumes_df = get_sample_resumes()

    ranked_df, jd_skills = screen_resumes(
        resumes_df, job_description, skill_weights=must_have_weights
    )

    os.makedirs(args.out_dir, exist_ok=True)
    csv_out = os.path.join(args.out_dir, "ranked_candidates.csv")
    img_out = os.path.join(args.out_dir, "candidate_ranking.png")
    md_out = os.path.join(args.out_dir, "screening_report.md")

    ranked_df.to_csv(csv_out, index=False)
    plot_rankings(ranked_df, img_out)
    export_recruiter_report(ranked_df, jd_skills, md_out)

    display_cols = ["rank", "candidate_id", "fit_tier", "final_score_%", "skill_match_%", "tfidf_similarity_%", "missing_skills"]
    print("\n" + ranked_df[display_cols].head(10).to_string(index=False))
    print(f"\nSaved outputs to '{args.out_dir}/': ranked_candidates.csv, screening_report.md, candidate_ranking.png")


if __name__ == "__main__":
    main()
