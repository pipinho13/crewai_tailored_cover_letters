"""
tools.py — Custom CrewAI tools for the CV & Cover Letter workflow.

CrewAI agents can use "tools" to take actions beyond pure reasoning.
A tool is simply a Python class that wraps a callable, annotated so
the LLM knows when and how to use it.

We define two tools here:
  1. CVLoaderTool                – reads the candidate's CV from disk so
     agents always work from the live file (no stale in-memory copies).
  2. JobDescriptionLoaderTool    – loads one of the 10 synthetic job
     descriptions from data/job_descriptions.json by id.
"""

import json
from pathlib import Path
from typing import Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 1. CVLoaderTool
# ---------------------------------------------------------------------------

class CVLoaderInput(BaseModel):
    """Input schema for the CV loader — no parameters needed."""
    dummy: str = Field(
        default="load",
        description="Pass any string; this tool ignores the input and loads the CV from disk."
    )


class CVLoaderTool(BaseTool):
    """Reads the candidate's CV from a Markdown file on disk."""

    name: str = "CV Loader"
    description: str = (
        "Loads the candidate's CV from disk and returns its full text. "
        "Use this at the start of any task that requires reading the CV."
    )
    args_schema: Type[BaseModel] = CVLoaderInput

    cv_path: str = str(
        Path(__file__).parent.parent / "data" / "ml_engineer_cv.md"
    )

    def _run(self, dummy: str = "load") -> str:
        path = Path(self.cv_path)
        if not path.exists():
            return f"ERROR: CV file not found at {path}."
        return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. JobDescriptionLoaderTool
# ---------------------------------------------------------------------------

class JobDescriptionLoaderInput(BaseModel):
    job_id: str = Field(
        description="Two-digit job id from data/job_descriptions.json, e.g. '01', '07'."
    )


class JobDescriptionLoaderTool(BaseTool):
    """Loads a single job description from data/job_descriptions.json by id.

    The JSON file holds 10 synthetic job descriptions. The agent that owns
    this tool calls it with a job_id and receives the full Markdown JD plus
    a header line summarising title, company, and seniority.
    """

    name: str = "Job Description Loader"
    description: str = (
        "Loads a stored job description by id (e.g. '01'..'10') from "
        "data/job_descriptions.json. Returns the full Markdown text "
        "including header (title, company, seniority, location)."
    )
    args_schema: Type[BaseModel] = JobDescriptionLoaderInput

    jobs_path: str = str(
        Path(__file__).parent.parent / "data" / "job_descriptions.json"
    )

    def _run(self, job_id: str) -> str:
        path = Path(self.jobs_path)
        if not path.exists():
            return f"ERROR: jobs file not found at {path}."

        data = json.loads(path.read_text(encoding="utf-8"))
        for job in data.get("jobs", []):
            if str(job.get("id")) == str(job_id):
                header = (
                    f"# {job['title']} @ {job['company']}\n\n"
                    f"**Industry:** {job['industry']}  \n"
                    f"**Location:** {job['location']}  \n"
                    f"**Seniority:** {job['seniority']}  \n\n"
                    f"---\n\n"
                )
                return header + job["description"]

        return f"ERROR: no job with id={job_id} in {path}."


# ---------------------------------------------------------------------------
# Module-level helpers (used by main.py — not exposed as agent tools)
# ---------------------------------------------------------------------------

def load_all_jobs() -> list[dict]:
    """Returns the list of all 10 jobs from data/job_descriptions.json."""
    path = Path(__file__).parent.parent / "data" / "job_descriptions.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("jobs", [])
