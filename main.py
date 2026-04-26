"""
main.py — Run the CrewAI pipeline against all 10 stored job descriptions.

For each job in data/job_descriptions.json the pipeline produces:
  • a tailored CV
  • a tailored cover letter
  • a fit evaluation with a 0-100 score and recommendation

Outputs are written to outputs/ as one Markdown file per job, plus a
_summary.md ranking all 10 jobs by fit score.

How to run
----------
  source .venv/bin/activate
  python main.py                 # process all 10 jobs
  python main.py --only 01 03 07 # process only those job ids
"""

import argparse
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv


OUTPUTS_DIR = Path(__file__).parent / "outputs"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the CrewAI pipeline across stored or user-supplied jobs.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Process only these stored job ids (e.g. --only 01 04 09).",
    )
    parser.add_argument(
        "--cv-file",
        default=None,
        help="Path to a Markdown CV file. Triggers custom single-job mode.",
    )
    parser.add_argument(
        "--jd-file",
        default=None,
        help="Path to a Markdown JD file. Required with --cv-file.",
    )
    parser.add_argument("--title",     default="Target role",
                        help="Job title for the custom run.")
    parser.add_argument("--company",   default="Target company",
                        help="Company name for the custom run.")
    parser.add_argument("--industry",  default="n/a",
                        help="Industry for the custom run.")
    parser.add_argument("--location",  default="n/a",
                        help="Location for the custom run.")
    parser.add_argument("--seniority", default="n/a",
                        help="Seniority for the custom run.")
    return parser.parse_args()


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def parse_fit_score(fit_text: str) -> tuple[float | None, str]:
    """Extract FIT_SCORE and RECOMMENDATION from the fit-evaluation text.

    Tolerates leftover markdown like '**FIT_SCORE:**' or '- FIT_SCORE:'.
    """
    score = None
    rec = ""
    score_match = re.search(
        r"\bFIT_SCORE\s*\**\s*:\s*\**\s*([0-9]+(?:\.[0-9]+)?)",
        fit_text,
    )
    if score_match:
        try:
            score = float(score_match.group(1))
        except ValueError:
            score = None
    rec_match = re.search(
        r"RECOMMENDATION\s*\**\s*:\s*\**\s*([^\n]+)",
        fit_text,
        re.IGNORECASE,
    )
    if rec_match:
        rec = rec_match.group(1).strip()
        rec = re.sub(r"\*+\s*$", "", rec).strip()  # trailing **
        rec = rec.strip("*-_ ").strip()
    return score, rec


def write_job_output(job: dict, result: dict, score: float | None, rec: str) -> Path:
    """Write a single Markdown file containing all 4 outputs for one job."""
    OUTPUTS_DIR.mkdir(exist_ok=True)
    filename = (
        f"job_{job['id']}_{slugify(job['company'])}_{slugify(job['title'])}.md"
    )
    path = OUTPUTS_DIR / filename

    score_str = f"{score:.1f}/100" if score is not None else "n/a"

    content = (
        f"# Application Package — {job['title']} @ {job['company']}\n\n"
        f"**Job ID:** {job['id']}  \n"
        f"**Industry:** {job['industry']}  \n"
        f"**Location:** {job['location']}  \n"
        f"**Seniority:** {job['seniority']}  \n"
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  \n"
        f"**Fit Score:** {score_str}  \n"
        f"**Recommendation:** {rec or 'n/a'}  \n\n"
        "---\n\n"
        "## 1. Fit Evaluation\n\n"
        f"{result['fit_evaluation']}\n\n"
        "---\n\n"
        "## 2. Tailored CV\n\n"
        f"{result['tailored_cv']}\n\n"
        "---\n\n"
        "## 3. Cover Letter\n\n"
        f"{result['cover_letter']}\n\n"
        "---\n\n"
        "## 4. Original Job Description (reference)\n\n"
        f"{result['job_description']}\n"
    )
    path.write_text(content, encoding="utf-8")
    return path


def write_summary(rows: list[dict]) -> Path:
    """Write outputs/_summary.md with all jobs ranked by fit score."""
    OUTPUTS_DIR.mkdir(exist_ok=True)
    path = OUTPUTS_DIR / "_summary.md"

    ranked = sorted(
        rows,
        key=lambda r: (r["score"] if r["score"] is not None else -1),
        reverse=True,
    )

    lines = [
        "# Application Summary\n",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        "",
        "| Rank | Job ID | Role | Company | Industry | Fit Score | Recommendation | File |",
        "|------|--------|------|---------|----------|-----------|----------------|------|",
    ]
    for rank, row in enumerate(ranked, 1):
        score_str = f"{row['score']:.1f}" if row["score"] is not None else "n/a"
        lines.append(
            f"| {rank} | {row['id']} | {row['title']} | {row['company']} | "
            f"{row['industry']} | {score_str} | {row['recommendation']} | "
            f"[{row['file'].name}]({row['file'].name}) |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_custom(args) -> None:
    """Single-job run with user-supplied CV and JD files."""
    from src.crew import parse_cv_from_text, process_job_from_text

    cv_path = Path(args.cv_file).expanduser()
    jd_path = Path(args.jd_file).expanduser()

    if not cv_path.exists():
        print(f"\n[ERROR] CV file not found: {cv_path}\n")
        sys.exit(1)
    if not jd_path.exists():
        print(f"\n[ERROR] JD file not found: {jd_path}\n")
        sys.exit(1)

    cv_text = cv_path.read_text(encoding="utf-8")
    jd_text = jd_path.read_text(encoding="utf-8")
    job_meta = {
        "id":        "custom",
        "title":     args.title,
        "company":   args.company,
        "industry":  args.industry,
        "location":  args.location,
        "seniority": args.seniority,
    }

    print("\n" + "=" * 70)
    print(f"  CREWAI PIPELINE — custom run")
    print(f"  CV: {cv_path}")
    print(f"  JD: {jd_path}")
    print(f"  Targeting: {job_meta['title']} @ {job_meta['company']}")
    print("=" * 70)

    parsed_cv = parse_cv_from_text(cv_text)
    result = process_job_from_text(parsed_cv, jd_text, job_meta)

    score, rec = parse_fit_score(result["fit_evaluation"])
    out_path = write_job_output(job_meta, result, score, rec)
    score_str = f"{score:.1f}/100" if score is not None else "n/a"

    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE (custom)")
    print("=" * 70)
    print(f"  Fit:  {score_str} ({rec or '?'})")
    print(f"  File: {out_path}")
    print("=" * 70 + "\n")


def main():
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        print("\n[ERROR] OPENAI_API_KEY is not set. Add it to .env.\n")
        sys.exit(1)

    args = parse_args()

    # Custom single-job branch (user-supplied CV + JD files).
    if args.cv_file or args.jd_file:
        if not (args.cv_file and args.jd_file):
            print("\n[ERROR] --cv-file and --jd-file must be used together.\n")
            sys.exit(1)
        run_custom(args)
        return

    # Imported after dotenv load so LLM clients pick up the key.
    from src.tools import load_all_jobs
    from src.crew import parse_cv_once, process_job

    jobs = load_all_jobs()
    if args.only:
        wanted = set(args.only)
        jobs = [j for j in jobs if j["id"] in wanted]

    if not jobs:
        print("[ERROR] No jobs to process (check --only ids).")
        sys.exit(1)

    print("\n" + "=" * 70)
    print(f"  CREWAI PIPELINE — processing {len(jobs)} job(s)")
    print("=" * 70)

    parsed_cv = parse_cv_once()

    rows: list[dict] = []
    for idx, job in enumerate(jobs, 1):
        print(f"\n[{idx}/{len(jobs)}] {job['title']} @ {job['company']}")
        try:
            result = process_job(parsed_cv, job)
        except Exception as exc:
            print(f"  [ERROR] {job['id']} failed: {exc}")
            continue

        score, rec = parse_fit_score(result["fit_evaluation"])
        out_path = write_job_output(job, result, score, rec)
        rows.append({
            "id": job["id"],
            "title": job["title"],
            "company": job["company"],
            "industry": job["industry"],
            "score": score,
            "recommendation": rec,
            "file": out_path,
        })
        score_str = f"{score:.1f}/100" if score is not None else "n/a"
        print(f"  → fit {score_str} ({rec or '?'}) — saved to {out_path.name}")

    summary_path = write_summary(rows)

    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Per-job files: {len(rows)}")
    print(f"  Summary:       {summary_path}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
