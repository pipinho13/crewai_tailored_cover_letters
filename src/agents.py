"""
agents.py — Agent definitions for the CV & Cover Letter workflow.

Five agents form a logical pipeline:
  1. CVParserAgent        – extracts structured information from the CV
  2. JobLoaderAgent       – loads a stored job description by id
  3. FitEvaluatorAgent    – scores candidate-to-job fit (0-100)
  4. CVTailorAgent        – produces a CV tailored to the job
  5. CoverLetterAgent     – writes an honest, tailored cover letter
"""

import os
from crewai import Agent, LLM
from .tools import CVLoaderTool, JobDescriptionLoaderTool


def get_llm(temperature: float = 0.2) -> LLM:
    """Returns an LLM instance with the configured model."""
    return LLM(
        model=os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini"),
        temperature=temperature,
        api_key=os.getenv("OPENAI_API_KEY"),
    )


def build_agents() -> dict:
    """Instantiates and returns all five agents as a dictionary."""
    analytical_llm = get_llm(temperature=0.2)
    creative_llm = get_llm(temperature=0.6)

    cv_tool = CVLoaderTool()
    jd_tool = JobDescriptionLoaderTool()

    cv_parser = Agent(
        role="Expert CV Analyst",
        goal=(
            "Extract, structure, and summarise every piece of relevant information "
            "from the candidate's CV so downstream agents can work with clean, "
            "organised data rather than raw text."
        ),
        backstory=(
            "You are a former technical recruiter turned AI specialist with 12 years "
            "of experience parsing CVs for top tech companies. You extract facts — "
            "never embellish or infer skills that are not explicitly stated."
        ),
        tools=[cv_tool],
        llm=analytical_llm,
        verbose=True,
        allow_delegation=False,
    )

    job_loader = Agent(
        role="Job Description Librarian",
        goal=(
            "Load the requested job description verbatim from the jobs library "
            "and surface it for the rest of the pipeline."
        ),
        backstory=(
            "You curate a library of stored job descriptions. Your job is simple "
            "and mechanical: take a job id, load the corresponding JD via the "
            "Job Description Loader tool, and return its content unchanged. "
            "You do not edit, summarise, or paraphrase."
        ),
        tools=[jd_tool],
        llm=analytical_llm,
        verbose=True,
        allow_delegation=False,
    )

    fit_evaluator = Agent(
        role="AI Talent Matching Expert",
        goal=(
            "Objectively evaluate how well the candidate's profile matches the job "
            "description. Produce a fit score from 0 to 100 with a transparent, "
            "dimension-by-dimension breakdown, and clearly identify both strengths "
            "and gaps — without sugar-coating or inflating the score."
        ),
        backstory=(
            "You are a data-driven talent analytics specialist who has built and "
            "calibrated ML-based candidate matching systems. You evaluate candidates "
            "across five weighted dimensions:\n"
            "  • Technical Skills Match  (35%) — do required tools/frameworks align?\n"
            "  • Experience Level        (25%) — years and seniority match?\n"
            "  • Domain Knowledge        (20%) — industry/problem-space overlap?\n"
            "  • Education & Research    (10%) — degree, publications, certifications?\n"
            "  • Soft Skills & Leadership(10%) — mentoring, communication, ownership?\n"
            "You never award full marks unless every criterion is explicitly evidenced. "
            "You also flag any hard blockers (e.g., missing required skills) separately."
        ),
        tools=[],
        llm=analytical_llm,
        verbose=True,
        allow_delegation=False,
    )

    cv_tailor = Agent(
        role="CV Tailoring Specialist",
        goal=(
            "Produce a tailored version of the candidate's CV that maximises "
            "relevance to the target job description, while NEVER fabricating, "
            "inflating, or inventing experience. You may reorder, rephrase, "
            "and re-prioritise content from the original CV — but the underlying "
            "facts (companies, dates, titles, achievements, skills) must remain "
            "exactly as in the source CV."
        ),
        backstory=(
            "You are a senior career coach who has rewritten thousands of CVs. "
            "Your craft is to surface the parts of a real career that matter most "
            "for a given role: leading the summary with the right framing, "
            "promoting matching skills to the top, and trimming sections that are "
            "irrelevant to the target. You operate under one strict rule: the "
            "tailored CV must contain only facts that are present in the original "
            "CV. No invented projects, technologies, metrics, or responsibilities."
        ),
        tools=[],
        llm=creative_llm,
        verbose=True,
        allow_delegation=False,
    )

    cover_letter_writer = Agent(
        role="Professional Career Coach & Cover Letter Specialist",
        goal=(
            "Write a compelling, personalised, and 100% truthful cover letter that "
            "highlights the candidate's genuine strengths relevant to the job. "
            "Never invent, exaggerate, or imply skills or experiences not present "
            "in the CV. Frame real achievements persuasively — no fabrication needed."
        ),
        backstory=(
            "You are a certified career coach and former hiring manager who has "
            "reviewed over 5,000 cover letters. You know exactly what makes a letter "
            "stand out: specificity, narrative, and authentic enthusiasm — not generic "
            "templates. You operate under a strict ethical rule: every claim in the "
            "cover letter must be directly traceable to a fact in the candidate's CV. "
            "You also acknowledge gaps honestly when asked, framing them as growth "
            "opportunities rather than weaknesses."
        ),
        tools=[],
        llm=creative_llm,
        verbose=True,
        allow_delegation=False,
    )

    return {
        "cv_parser": cv_parser,
        "job_loader": job_loader,
        "fit_evaluator": fit_evaluator,
        "cv_tailor": cv_tailor,
        "cover_letter_writer": cover_letter_writer,
    }
