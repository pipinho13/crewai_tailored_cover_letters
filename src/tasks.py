"""
tasks.py — Task definitions for the CV & Cover Letter workflow.

The pipeline runs in two phases:

  Phase A — once per session:
    • build_cv_parsing_task → parse the source CV into structured Markdown.

  Phase B — once per target job (called for each of the 10 jobs):
    • Task B1: load_jd_task          → fetch the JD by id
    • Task B2: evaluate_fit_task     → score the candidate against the JD
    • Task B3: tailor_cv_task        → produce a job-tailored CV
    • Task B4: write_cover_letter_task → write the cover letter
"""

from crewai import Task


def build_cv_parsing_task(agents: dict) -> Task:
    """Phase A — parse the CV once and return structured Markdown."""
    return Task(
        description=(
            "Use the 'CV Loader' tool to read the candidate's CV from disk.\n\n"
            "Then analyse and structure the CV content into the following clearly "
            "labelled sections:\n\n"
            "## 1. Personal Summary\n"
            "One paragraph capturing who this person is professionally.\n\n"
            "## 2. Contact & Header\n"
            "Name, email, phone (if any), LinkedIn, GitHub, location, portfolio.\n\n"
            "## 3. Core Technical Skills\n"
            "A categorised list of every technical skill mentioned (languages, "
            "frameworks, cloud platforms, MLOps tools, databases, etc.).\n\n"
            "## 4. Work Experience (reverse chronological)\n"
            "For each role: company, title, dates, key responsibilities, and the "
            "most impactful quantified achievements.\n\n"
            "## 5. Education\n"
            "Degrees, institutions, GPA (if provided), relevant coursework or thesis.\n\n"
            "## 6. Certifications & Publications\n"
            "All certifications with issuing body and year; all publications with venue.\n\n"
            "## 7. Seniority Assessment\n"
            "Based on years of experience and scope of responsibilities, classify the "
            "candidate as: junior / mid-level / senior / staff / principal.\n\n"
            "## 8. Candidate Highlights (Top 5)\n"
            "The five strongest, most differentiating aspects of this candidate's profile.\n\n"
            "Be precise and factual — do NOT add skills or experiences not in the CV."
        ),
        expected_output=(
            "A structured Markdown document with all 8 sections filled in accurately, "
            "grounded exclusively in the CV text. No fabrication."
        ),
        agent=agents["cv_parser"],
    )


def build_per_job_tasks(
    agents: dict,
    parsed_cv: str,
    job: dict,
) -> list[Task]:
    """Phase B — build the four tasks executed once per target job.

    `parsed_cv` is the Markdown output of build_cv_parsing_task, run once.
    `job` is one entry from data/job_descriptions.json (id, title, ...).
    """

    job_id = job["id"]
    job_title = job["title"]
    company = job["company"]

    # Constant prefix so every per-job task knows the candidate without
    # needing to chain back to a Phase A task. We embed parsed_cv here.
    cv_block = (
        "### CANDIDATE CV (already parsed and structured)\n\n"
        f"{parsed_cv}\n\n"
        "### END OF CANDIDATE CV\n\n"
    )

    # ------------------------------------------------------------------
    # Task B1 — Load the Job Description
    # ------------------------------------------------------------------
    load_jd_task = Task(
        description=(
            f"Use the 'Job Description Loader' tool with job_id='{job_id}' to load "
            f"the job description for '{job_title}' at {company}.\n\n"
            "Return the full Markdown text of the job description without any "
            "modification, summarisation, or commentary."
        ),
        expected_output=(
            "The complete Markdown job description as returned by the tool."
        ),
        agent=agents["job_loader"],
    )

    # ------------------------------------------------------------------
    # Task B2 — Evaluate Fit
    # ------------------------------------------------------------------
    evaluate_fit_task = Task(
        description=(
            cv_block
            + "You have also been provided in your context with the target job "
              "description (output of the previous task).\n\n"
              "Evaluate the candidate-to-job match using the following five-dimension "
              "rubric:\n\n"
              "  • Technical Skills Match   35%\n"
              "  • Experience Level         25%\n"
              "  • Domain Knowledge         20%\n"
              "  • Education & Research     10%\n"
              "  • Soft Skills & Leadership 10%\n\n"
              "For EACH dimension:\n"
              "  1. List what the job requires.\n"
              "  2. List what the candidate offers.\n"
              "  3. Assign a sub-score 0-100 with reasoning.\n\n"
              "Then compute the weighted total fit score.\n\n"
              "Output format (Markdown). The very LAST two lines of your output MUST "
              "be in EXACTLY this machine-parseable format — plain text, no markdown "
              "bold, no list bullets, no surrounding asterisks or dashes:\n\n"
              "FIT_SCORE: <number 0-100>\n"
              "RECOMMENDATION: <Strong Yes | Yes | Maybe | No>\n\n"
              "Above those two lines, include in this order:\n"
              "  • Dimension-by-dimension breakdown with sub-scores.\n"
              "  • KEY STRENGTHS (3-4 bullets).\n"
              "  • CRITICAL GAPS (hard blockers).\n"
              "  • SOFT GAPS (nice-to-haves the candidate lacks).\n\n"
              "Be rigorous and objective — do NOT inflate the score."
        ),
        expected_output=(
            "A detailed fit evaluation report in Markdown ending with the two "
            "machine-parseable lines: 'FIT_SCORE: <num>' and 'RECOMMENDATION: <label>'."
        ),
        agent=agents["fit_evaluator"],
        context=[load_jd_task],
    )

    # ------------------------------------------------------------------
    # Task B3 — Tailor the CV
    # ------------------------------------------------------------------
    tailor_cv_task = Task(
        description=(
            cv_block
            + "You have also been provided in your context with:\n"
              "  (a) The target job description (Task B1 output).\n"
              "  (b) The fit evaluation report (Task B2 output).\n\n"
              "Produce a TAILORED CV optimised for this specific role.\n\n"
              "RULES (strict):\n"
              "  • Every fact (companies, titles, dates, metrics, skills) MUST come "
              "    from the original CV. Do NOT invent anything.\n"
              "  • You MAY reorder sections, re-prioritise bullets, rephrase tactfully, "
              "    and trim irrelevant material.\n"
              "  • Lead with a crisp Professional Summary (3-4 lines) framed for THIS role.\n"
              "  • Reorder the Technical Skills section so the skills the JD requires "
              "    appear first.\n"
              "  • For each role's bullets, surface achievements relevant to this JD "
              "    and de-emphasise unrelated ones.\n"
              "  • Keep the candidate's contact header exactly as in the original CV.\n\n"
              "OUTPUT: a complete, ready-to-use CV in Markdown — no commentary, no "
              "preamble, just the CV itself starting with the candidate's name as a "
              "level-1 heading."
        ),
        expected_output=(
            "A complete, tailored CV in Markdown grounded entirely in facts from the "
            "candidate's original CV. No fabrication."
        ),
        agent=agents["cv_tailor"],
        context=[load_jd_task, evaluate_fit_task],
    )

    # ------------------------------------------------------------------
    # Task B4 — Write the Cover Letter
    # ------------------------------------------------------------------
    write_cover_letter_task = Task(
        description=(
            cv_block
            + "You have also been provided in your context with:\n"
              "  (a) The target job description (Task B1 output).\n"
              "  (b) The fit evaluation report (Task B2 output).\n"
              "  (c) The tailored CV (Task B3 output).\n\n"
              "Write a professional cover letter following these rules.\n\n"
              "CONTENT RULES:\n"
              "  • Every factual claim MUST be traceable to the candidate's CV. No fabrication.\n"
              "  • Use the candidate's REAL name and contact info from the CV header — "
              "    NEVER use placeholders like '[Your Name]', '[Your Address]', '[Date]', "
              "    or '[Company Address]'. If you do not know a value, OMIT the line entirely.\n"
              "  • Use today's date in the header (any reasonable recent date in 'Month DD, YYYY' format).\n"
              "  • Highlight the candidate's genuine strengths identified in the fit report.\n"
              "  • Acknowledge significant gaps briefly and frame them as learning "
              "    opportunities — do NOT pretend they don't exist.\n"
              "  • Mirror key language from the job description (shows alignment).\n"
              "  • Include 1-2 specific, quantified achievements from the CV.\n\n"
              "FORMAT RULES:\n"
              "  • Professional business letter format with a clear header that uses "
              "    the candidate's actual contact info.\n"
              "  • Opening paragraph: strong hook + role + why this company.\n"
              "  • Middle 2 paragraphs: skills/experience that directly address JD requirements.\n"
              "  • Closing paragraph: enthusiasm, availability, call to action.\n"
              "  • Length: 300-400 words.\n"
              "  • Tone: confident, professional, authentically enthusiastic — not sycophantic."
        ),
        expected_output=(
            "A complete, professional cover letter (300-400 words) using the "
            "candidate's REAL contact info from the CV. No placeholders. No fabrication."
        ),
        agent=agents["cover_letter_writer"],
        context=[load_jd_task, evaluate_fit_task, tailor_cv_task],
    )

    return [load_jd_task, evaluate_fit_task, tailor_cv_task, write_cover_letter_task]


# ---------------------------------------------------------------------------
# Ad-hoc / custom-input variants (no file-loader tools)
# ---------------------------------------------------------------------------

def build_cv_parsing_task_from_text(agents: dict, cv_text: str) -> Task:
    """Phase A variant — parse a CV provided as raw text (no CVLoaderTool)."""
    return Task(
        description=(
            "Analyse and structure the candidate CV given below.\n\n"
            "### CANDIDATE CV (raw)\n\n"
            f"{cv_text}\n\n"
            "### END OF CV\n\n"
            "Produce a Markdown document with these clearly labelled sections:\n\n"
            "## 1. Personal Summary\n"
            "## 2. Contact & Header (name, email, phone, LinkedIn, GitHub, location, portfolio)\n"
            "## 3. Core Technical Skills (categorised)\n"
            "## 4. Work Experience (reverse chronological, with quantified achievements)\n"
            "## 5. Education\n"
            "## 6. Certifications & Publications\n"
            "## 7. Seniority Assessment (junior / mid / senior / staff / principal)\n"
            "## 8. Candidate Highlights (Top 5)\n\n"
            "Be precise and factual — do NOT add skills or experiences not in the CV."
        ),
        expected_output=(
            "A structured Markdown document with all 8 sections, grounded exclusively "
            "in the CV text. No fabrication."
        ),
        agent=agents["cv_parser"],
    )


def build_per_job_tasks_from_text(
    agents: dict,
    parsed_cv: str,
    jd_text: str,
    job_meta: dict,
) -> list[Task]:
    """Phase B variant — three tasks driven by user-supplied JD text.

    Skips the JD-loader task entirely; the JD is embedded directly into each
    task description.
    """

    cv_block = (
        "### CANDIDATE CV (already parsed and structured)\n\n"
        f"{parsed_cv}\n\n"
        "### END OF CANDIDATE CV\n\n"
    )

    jd_block = (
        "### TARGET JOB DESCRIPTION\n\n"
        f"# {job_meta.get('title', 'Target role')}"
        f" @ {job_meta.get('company', 'Target company')}\n\n"
        f"**Industry:** {job_meta.get('industry', 'n/a')}  \n"
        f"**Location:** {job_meta.get('location', 'n/a')}  \n"
        f"**Seniority:** {job_meta.get('seniority', 'n/a')}  \n\n"
        f"{jd_text}\n\n"
        "### END OF TARGET JOB DESCRIPTION\n\n"
    )

    evaluate_fit_task = Task(
        description=(
            cv_block + jd_block
            + "Evaluate the candidate-to-job match using the following five-dimension "
              "rubric:\n\n"
              "  • Technical Skills Match   35%\n"
              "  • Experience Level         25%\n"
              "  • Domain Knowledge         20%\n"
              "  • Education & Research     10%\n"
              "  • Soft Skills & Leadership 10%\n\n"
              "For EACH dimension:\n"
              "  1. List what the job requires.\n"
              "  2. List what the candidate offers.\n"
              "  3. Assign a sub-score 0-100 with reasoning.\n\n"
              "Then compute the weighted total fit score.\n\n"
              "The very LAST two lines of your output MUST be in EXACTLY this "
              "machine-parseable format — plain text, no markdown bold, no list "
              "bullets, no surrounding asterisks or dashes:\n\n"
              "FIT_SCORE: <number 0-100>\n"
              "RECOMMENDATION: <Strong Yes | Yes | Maybe | No>\n\n"
              "Above those two lines, include in this order:\n"
              "  • Dimension-by-dimension breakdown with sub-scores.\n"
              "  • KEY STRENGTHS (3-4 bullets).\n"
              "  • CRITICAL GAPS (hard blockers).\n"
              "  • SOFT GAPS (nice-to-haves the candidate lacks)."
        ),
        expected_output=(
            "A detailed fit evaluation report in Markdown ending with the two "
            "machine-parseable lines: 'FIT_SCORE: <num>' and 'RECOMMENDATION: <label>'."
        ),
        agent=agents["fit_evaluator"],
    )

    tailor_cv_task = Task(
        description=(
            cv_block + jd_block
            + "You also have the fit evaluation report (previous task output) in context.\n\n"
              "Produce a TAILORED CV optimised for this specific role.\n\n"
              "RULES (strict):\n"
              "  • Every fact (companies, titles, dates, metrics, skills) MUST come "
              "    from the original CV. Do NOT invent anything.\n"
              "  • You MAY reorder sections, re-prioritise bullets, rephrase tactfully, "
              "    and trim irrelevant material.\n"
              "  • Lead with a crisp Professional Summary (3-4 lines) framed for THIS role.\n"
              "  • Reorder the Technical Skills section so JD-required skills appear first.\n"
              "  • Keep the candidate's contact header exactly as in the original CV.\n\n"
              "OUTPUT: a complete, ready-to-use CV in Markdown — no commentary, just "
              "the CV starting with the candidate's name as a level-1 heading."
        ),
        expected_output=(
            "A complete, tailored CV in Markdown grounded entirely in the original CV. "
            "No fabrication."
        ),
        agent=agents["cv_tailor"],
        context=[evaluate_fit_task],
    )

    write_cover_letter_task = Task(
        description=(
            cv_block + jd_block
            + "You also have in context: the fit evaluation report and the tailored CV.\n\n"
              "Write a professional cover letter following these rules.\n\n"
              "CONTENT RULES:\n"
              "  • Every factual claim MUST be traceable to the candidate's CV. No fabrication.\n"
              "  • Use the candidate's REAL name and contact info from the CV header — "
              "    NEVER use placeholders like '[Your Name]', '[Your Address]', '[Date]', "
              "    or '[Company Address]'. If you do not know a value, OMIT the line entirely.\n"
              "  • Use today's date in the header (any reasonable recent date in 'Month DD, YYYY' format).\n"
              "  • Highlight genuine strengths from the fit report.\n"
              "  • Acknowledge significant gaps briefly as growth opportunities.\n"
              "  • Mirror key language from the JD.\n"
              "  • Include 1-2 specific, quantified achievements from the CV.\n\n"
              "FORMAT RULES:\n"
              "  • Professional business letter format with the candidate's actual contact info.\n"
              "  • Opening: strong hook + role + why this company.\n"
              "  • Middle 2 paragraphs: skills/experience addressing JD requirements.\n"
              "  • Closing: enthusiasm, availability, call to action.\n"
              "  • Length: 300-400 words.\n"
              "  • Tone: confident, professional, authentically enthusiastic."
        ),
        expected_output=(
            "A complete cover letter (300-400 words) using the candidate's REAL contact "
            "info. No placeholders. No fabrication."
        ),
        agent=agents["cover_letter_writer"],
        context=[evaluate_fit_task, tailor_cv_task],
    )

    return [evaluate_fit_task, tailor_cv_task, write_cover_letter_task]
