"""
crew.py — Assembles and runs the CrewAI Crews.

Two crews are exposed:

  parse_cv_once()
    A small one-agent / one-task crew that parses the source CV into
    structured Markdown. Run this ONCE per session and pass the result
    into every per-job run.

  process_job(parsed_cv, job)
    A four-task crew that runs end-to-end for a single target job:
      load JD → evaluate fit → tailor CV → write cover letter
    Returns a dict with each task's raw output keyed by name.
"""

from crewai import Crew, Process

from .agents import build_agents
from .tasks import (
    build_cv_parsing_task,
    build_cv_parsing_task_from_text,
    build_per_job_tasks,
    build_per_job_tasks_from_text,
)


def _raw(task) -> str:
    out = getattr(task, "output", None)
    if out is None:
        return ""
    return getattr(out, "raw", str(out))


def parse_cv_once() -> str:
    """Parse the candidate CV once. Returns structured Markdown."""
    agents = build_agents()
    parse_task = build_cv_parsing_task(agents)

    crew = Crew(
        agents=[agents["cv_parser"]],
        tasks=[parse_task],
        process=Process.sequential,
        verbose=True,
        memory=False,
    )

    print("\n" + "=" * 70)
    print("  PHASE A — Parsing the candidate CV (one-time)")
    print("=" * 70 + "\n")

    result = crew.kickoff()
    return result.raw if hasattr(result, "raw") else str(result)


def process_job(parsed_cv: str, job: dict) -> dict:
    """Run the per-job pipeline for a single target job.

    Returns
    -------
    dict
        {
          "job_description": str,   # output of Task B1
          "fit_evaluation":  str,   # output of Task B2
          "tailored_cv":     str,   # output of Task B3
          "cover_letter":    str,   # output of Task B4
        }
    """
    agents = build_agents()
    tasks = build_per_job_tasks(agents=agents, parsed_cv=parsed_cv, job=job)

    crew = Crew(
        agents=[
            agents["job_loader"],
            agents["fit_evaluator"],
            agents["cv_tailor"],
            agents["cover_letter_writer"],
        ],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        memory=False,
    )

    print("\n" + "─" * 70)
    print(f"  PHASE B — job {job['id']}: {job['title']} @ {job['company']}")
    print("─" * 70 + "\n")

    crew.kickoff()

    # After kickoff, each task object exposes .output (TaskOutput).
    load_jd_task, evaluate_fit_task, tailor_cv_task, write_cl_task = tasks

    return {
        "job_description": _raw(load_jd_task),
        "fit_evaluation":  _raw(evaluate_fit_task),
        "tailored_cv":     _raw(tailor_cv_task),
        "cover_letter":    _raw(write_cl_task),
    }


# ---------------------------------------------------------------------------
# Ad-hoc / custom-input variants (no file-loader tools)
# ---------------------------------------------------------------------------

def parse_cv_from_text(cv_text: str) -> str:
    """Parse a user-supplied CV (raw text). Returns structured Markdown."""
    agents = build_agents()
    parse_task = build_cv_parsing_task_from_text(agents, cv_text)

    crew = Crew(
        agents=[agents["cv_parser"]],
        tasks=[parse_task],
        process=Process.sequential,
        verbose=True,
        memory=False,
    )

    print("\n" + "=" * 70)
    print("  PHASE A — Parsing user-supplied CV")
    print("=" * 70 + "\n")

    result = crew.kickoff()
    return result.raw if hasattr(result, "raw") else str(result)


def process_job_from_text(parsed_cv: str, jd_text: str, job_meta: dict) -> dict:
    """Run the per-job pipeline against a user-supplied JD (raw text).

    job_meta should contain: title, company, industry, location, seniority.
    """
    agents = build_agents()
    tasks = build_per_job_tasks_from_text(
        agents=agents,
        parsed_cv=parsed_cv,
        jd_text=jd_text,
        job_meta=job_meta,
    )

    crew = Crew(
        agents=[
            agents["fit_evaluator"],
            agents["cv_tailor"],
            agents["cover_letter_writer"],
        ],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        memory=False,
    )

    print("\n" + "─" * 70)
    print(
        f"  PHASE B (custom) — {job_meta.get('title', '?')} "
        f"@ {job_meta.get('company', '?')}"
    )
    print("─" * 70 + "\n")

    crew.kickoff()

    evaluate_fit_task, tailor_cv_task, write_cl_task = tasks

    return {
        "job_description": jd_text,
        "fit_evaluation":  _raw(evaluate_fit_task),
        "tailored_cv":     _raw(tailor_cv_task),
        "cover_letter":    _raw(write_cl_task),
    }
