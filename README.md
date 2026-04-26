# CrewAI Tutorial: AI-Powered CV Tailor, Cover Letter Generator & Fit Scorer

> **Build a multi-agent CrewAI pipeline that takes a candidate's CV, evaluates it against a library of 10 stored job descriptions (or a custom JD you supply), and produces — for every job — a tailored CV, a tailored cover letter, and a transparent 0–100 fit score with a hiring recommendation. Powered by [CrewAI](https://docs.crewai.com) and OpenAI.**

---

## Table of Contents

1. [What You'll Build](#what-youll-build)
2. [Why This Use Case?](#why-this-use-case)
3. [CrewAI Concepts in 60 Seconds](#crewai-concepts-in-60-seconds)
4. [Architecture](#architecture)
5. [Project Structure](#project-structure)
6. [Setup](#setup)
7. [Two Run Modes](#two-run-modes)
   - [Mode 1 — Library mode (10 stored jobs)](#mode-1--library-mode-10-stored-jobs)
   - [Mode 2 — Custom mode (your CV + your JD)](#mode-2--custom-mode-your-cv--your-jd)
8. [How It Works — Agent by Agent](#how-it-works--agent-by-agent)
9. [How It Works — Task by Task](#how-it-works--task-by-task)
10. [Understanding the Output](#understanding-the-output)
11. [The Fit-Score Rubric](#the-fit-score-rubric)
12. [Adding or Editing Jobs in the Library](#adding-or-editing-jobs-in-the-library)
13. [Customising the Project](#customising-the-project)
14. [Cost & Latency](#cost--latency)
15. [Troubleshooting](#troubleshooting)
16. [Key Takeaways](#key-takeaways)

---

## What You'll Build

A **two-phase, multi-agent CrewAI pipeline** that:

1. **Phase A** — parses the candidate's CV once into a structured Markdown profile.
2. **Phase B** — for each target job, runs a four-task sub-pipeline:
   - Loads the job description.
   - Scores the candidate-to-job fit on a 0–100 weighted rubric.
   - Produces a **tailored CV** that re-prioritises real CV content for this specific role.
   - Writes a **tailored cover letter** that uses the candidate's real contact info and never fabricates.

Five specialised agents collaborate inside the pipeline:

```
┌──────────────────────────────┐
│  📄 Candidate CV (Markdown)  │
│  📁 Job library (JSON × 10)  │ ← or a single user-supplied JD file
└──────────────┬───────────────┘
               │
               ▼
   ┌──────────────────────┐
   │  Agent 1             │
   │  CV Parser           │ ← runs ONCE, outputs structured CV profile
   └──────────┬───────────┘
              │  parsed_cv (string)
              ▼
   ─── per-job loop (×10 in library mode, ×1 in custom mode) ───
              │
              ▼
   ┌──────────────────────┐
   │  Agent 2             │
   │  Job Loader          │ ← loads JD by id (or skipped in custom mode)
   └──────────┬───────────┘
              ▼
   ┌──────────────────────┐
   │  Agent 3             │
   │  Fit Evaluator       │ ← 5-dimension rubric, score 0–100, recommendation
   └──────────┬───────────┘
              ▼
   ┌──────────────────────┐
   │  Agent 4             │
   │  CV Tailor           │ ← reorders/rephrases CV for this role (no fabrication)
   └──────────┬───────────┘
              ▼
   ┌──────────────────────┐
   │  Agent 5             │
   │  Cover Letter Writer │ ← honest 300–400 word letter, real contact info
   └──────────┬───────────┘
              │
              ▼
   ┌──────────────────────┐
   │  📝 outputs/         │
   │   ├ job_<n>_<co>.md  │ ← one per job: fit + tailored CV + letter + JD
   │   └ _summary.md      │ ← all jobs ranked by fit score
   └──────────────────────┘
```

**Sample output (truncated):**
```
| Rank | Role                            | Company  | Fit  | Recommendation |
|------|---------------------------------|----------|------|----------------|
| 1    | Senior ML Engineer              | Stripe   | 94.8 | Strong Yes     |
| 2    | Senior NLP / LLM Engineer       | Anthropic| 94.0 | Strong Yes     |
| 3    | Senior Data Scientist – Audio   | Spotify  | 91.0 | Yes            |
| ...  |                                 |          |      |                |
| 10   | Senior Computer Vision Engineer | Tesla    | 55.5 | No             |
```

---

## Why This Use Case?

Most CrewAI tutorials show a "research + write blog post" toy workflow. This one is different:

| Aspect | This project |
|---|---|
| **Multi-tool agents** | Custom Python tools for CV loading and JD library lookup. |
| **Context chaining** | Five-agent pipeline where each agent reads structured output of the previous. |
| **Quantified output** | A 0–100 fit score with a transparent five-dimension rubric. |
| **Ethical constraint** | The tailor and writer agents are prompted to never fabricate; the rubric forbids score inflation. |
| **Two execution modes** | Library mode (process N stored jobs in one run) and custom mode (one ad-hoc job from the CLI). |
| **Machine-parseable output** | Each fit evaluation ends with a strict `FIT_SCORE: ` / `RECOMMENDATION: ` footer that `main.py` parses to build the ranked summary. |
| **Real-world applicability** | Swap in your own CV and you have a personal job-fit lab. |

---

## CrewAI Concepts in 60 Seconds

### Agent
An autonomous worker powered by an LLM. You give it a `role`, `goal`, `backstory`, optional `tools`, and an `llm`.

### Task
A unit of work assigned to an Agent. You give it a `description` (the prompt), `expected_output`, the executing `agent`, and optionally a `context` list of upstream tasks whose outputs are injected as additional context.

### Tool
A Python class wrapping a callable. Agents invoke tools at reasoning time when they need information or actions beyond pure LLM generation. We use two: `CVLoaderTool` (reads the CV file) and `JobDescriptionLoaderTool` (reads JD #N from JSON).

### Crew
The orchestrator — takes Agents + Tasks and runs them with a `Process`. We use `Process.sequential` because our pipeline has a fixed, linear order.

```python
from crewai import Crew, Process

crew = Crew(agents=[...], tasks=[...], process=Process.sequential, verbose=True)
result = crew.kickoff()
print(result.raw)  # string output of the final task
```

After `kickoff()`, every task object exposes `.output.raw`, which is how we recover *intermediate* outputs (fit evaluation, tailored CV) — not just the final cover letter.

---

## Architecture

The pipeline is split into **two crews** to avoid re-parsing the CV for every job:

### Phase A crew (1 agent, 1 task) — runs once
- **Agent:** `cv_parser`
- **Task:** read `data/ml_engineer_cv.md` (or a user-supplied file) and produce a structured 8-section Markdown profile.

### Phase B crew (4 agents, 4 tasks) — runs once *per job*
- **Task B1 — Load JD** (agent: `job_loader`) — fetches the JD by id from `data/job_descriptions.json`.
- **Task B2 — Evaluate Fit** (agent: `fit_evaluator`) — applies the 5-dimension rubric, ends output with strict `FIT_SCORE` / `RECOMMENDATION` lines.
- **Task B3 — Tailor CV** (agent: `cv_tailor`) — produces a CV that reorders and rephrases the candidate's real content to maximise relevance.
- **Task B4 — Write Cover Letter** (agent: `cover_letter_writer`) — writes a 300–400 word letter using the candidate's real contact info.

The parsed CV from Phase A is injected into every Phase B task description (so each per-job crew sees it), and `context=[…]` chains Phase B tasks together.

A parallel **custom mode** exists: when the user provides `--cv-file` and `--jd-file`, the loader tool calls are skipped and CV/JD text is embedded directly into the task descriptions (Phase B has only 3 tasks: fit eval → tailor CV → cover letter).

---

## Project Structure

```
crewai_use_case/
│
├── README.md                    ← You are here
├── requirements.txt             ← Python dependencies
├── .env                         ← OPENAI_API_KEY etc. (git-ignored)
├── .gitignore
│
├── main.py                      ← CLI entry point
│
├── data/
│   ├── ml_engineer_cv.md        ← Default candidate CV (swap for yours)
│   ├── job_descriptions.json    ← 10 synthetic JDs
│   └── examples/
│       └── retailai_ml_engineer_jd.md   ← Sample JD for custom mode
│
├── src/
│   ├── __init__.py
│   ├── tools.py                 ← CVLoaderTool, JobDescriptionLoaderTool, load_all_jobs()
│   ├── agents.py                ← The 5 agent definitions
│   ├── tasks.py                 ← Library-mode + custom-mode task builders
│   └── crew.py                  ← parse_cv_once, process_job, parse_cv_from_text, process_job_from_text
│
└── outputs/                     ← Generated: per-job .md files + _summary.md
```

---

## Setup

### Prerequisites
- Python 3.11+
- An [OpenAI API key](https://platform.openai.com/api-keys)

### Step 1 — Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Configure your API key

Create `.env` in the project root with:

```
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL_NAME=gpt-4o-mini   # or gpt-4o for higher quality
```

> **Cost note** — A full 10-job library run with `gpt-4o-mini` typically costs **$0.05–$0.20**. With `gpt-4o` it can be **$1–$3**.

---

## Two Run Modes

### Mode 1 — Library mode (10 stored jobs)

Process **all 10 jobs** in `data/job_descriptions.json`:

```bash
python main.py
```

Process **only specific jobs** by id:

```bash
python main.py --only 01 03 07
```

Outputs land in `outputs/`:
- `job_<id>_<company>_<role>.md` — one file per job, containing the fit evaluation, tailored CV, cover letter, and original JD.
- `_summary.md` — Markdown table of all jobs ranked by fit score, with links to each per-job file.

### Mode 2 — Custom mode (your CV + your JD)

Pass paths to a Markdown CV and a Markdown JD, plus metadata flags:

```bash
python main.py \
  --cv-file data/ml_engineer_cv.md \
  --jd-file data/examples/retailai_ml_engineer_jd.md \
  --title    "ML Engineer - Forecasting" \
  --company  "RetailAI" \
  --industry "retail / e-commerce" \
  --location "Remote (US)" \
  --seniority "senior"
```

This produces a single output file `outputs/job_custom_<company>_<role>.md`.

> The CV and JD files are plain Markdown. The metadata flags are used only for **labelling** the output and the cover-letter target (the CV/JD content drives the actual model reasoning).

---

## How It Works — Agent by Agent

All five agents are defined in `src/agents.py`. They share a low-temperature analytical LLM (`temperature=0.2`) except for the two creative agents, which use `temperature=0.6` for more natural prose.

### Agent 1 — CV Parser
- **Role:** Expert CV Analyst.
- **Tool:** `CVLoaderTool` (or none, in custom mode where the CV is inlined into the task description).
- **Output:** A Markdown profile with 8 sections (Personal Summary, Contact, Skills, Experience, Education, Certifications & Publications, Seniority, Top-5 Highlights).
- **Why:** Raw CVs are noisy. Producing clean structured data upfront means downstream agents work from consistent inputs — like an ETL step.

### Agent 2 — Job Loader
- **Role:** Job Description Librarian.
- **Tool:** `JobDescriptionLoaderTool` — looks up a JD by id from `data/job_descriptions.json`.
- **Output:** The full Markdown JD (header + body), unchanged.
- **Why:** Mechanical retrieval, modelled as an agent so the rest of the pipeline stays uniform. (Skipped entirely in custom mode.)

### Agent 3 — Fit Evaluator
- **Role:** AI Talent Matching Expert.
- **Tool:** none — reasons over context.
- **Rubric (in backstory + task description):**
  - Technical Skills Match — 35%
  - Experience Level — 25%
  - Domain Knowledge — 20%
  - Education & Research — 10%
  - Soft Skills & Leadership — 10%
- **Output:** A dimension-by-dimension breakdown, key strengths, critical gaps, soft gaps, and a final two-line machine-parseable footer:
  ```
  FIT_SCORE: <0–100>
  RECOMMENDATION: <Strong Yes | Yes | Maybe | No>
  ```
- **Why a rubric in the backstory?** Embedding the rubric in the agent's persona surfaces it in *every* internal reasoning step, not just the final answer — making scoring more consistent across runs.

### Agent 4 — CV Tailor *(new in this revision)*
- **Role:** CV Tailoring Specialist.
- **Tool:** none — reasons over the parsed CV + JD + fit report.
- **Strict rule:** Every fact (companies, dates, titles, metrics, skills) must come from the original CV. The agent may **reorder, re-prioritise, and rephrase**, but **never invent** projects, technologies, or numbers.
- **Output:** A complete, ready-to-use Markdown CV with the JD-relevant skills and achievements promoted to the top.

### Agent 5 — Cover Letter Writer
- **Role:** Professional Career Coach & Cover Letter Specialist.
- **Tool:** none.
- **Output:** A 300–400 word business letter with:
  - The candidate's **real** contact info from the CV (no `[Your Name]` placeholders).
  - Today's date (no `[Date]` placeholder).
  - 1–2 quantified achievements traceable to the CV.
  - Honest acknowledgement of significant gaps, framed as growth opportunities.
  - Mirrored language from the JD where genuinely applicable.

---

## How It Works — Task by Task

All tasks are defined in `src/tasks.py`. Two builder functions correspond to library mode; two more correspond to custom mode.

### Library mode

| Builder | Returns | Used by |
|---|---|---|
| `build_cv_parsing_task(agents)` | 1 Task | `parse_cv_once()` |
| `build_per_job_tasks(agents, parsed_cv, job)` | 4 Tasks (load JD → fit → tailor CV → letter) | `process_job()` |

### Custom mode

| Builder | Returns | Used by |
|---|---|---|
| `build_cv_parsing_task_from_text(agents, cv_text)` | 1 Task (CV inlined) | `parse_cv_from_text()` |
| `build_per_job_tasks_from_text(agents, parsed_cv, jd_text, job_meta)` | 3 Tasks (fit → tailor CV → letter; no loader) | `process_job_from_text()` |

The custom-mode builders inline the CV and JD directly into each task's `description`, removing the need for the loader tools.

In every task description we use a labelled block to make the boundaries explicit to the LLM:

```
### CANDIDATE CV (already parsed and structured)
…
### END OF CANDIDATE CV

### TARGET JOB DESCRIPTION
…
### END OF TARGET JOB DESCRIPTION
```

---

## Understanding the Output

A per-job output file (`outputs/job_<id>_<company>_<role>.md`) has four sections:

```markdown
# Application Package — <Role> @ <Company>

**Job ID:** 03
**Industry:** streaming / media
**Location:** Los Gatos, CA
**Fit Score:** 88.8/100
**Recommendation:** Yes

## 1. Fit Evaluation
<dimension-by-dimension breakdown, strengths/gaps, ending in
 FIT_SCORE: 88.8 and RECOMMENDATION: Yes>

## 2. Tailored CV
<a complete CV in Markdown, reordered and rephrased for this role>

## 3. Cover Letter
<300–400 word business letter using the candidate's real contact info>

## 4. Original Job Description (reference)
<the JD that drove this run>
```

The `_summary.md` file holds a single Markdown table:

```markdown
| Rank | Job ID | Role | Company | Industry | Fit Score | Recommendation | File |
| 1    | 01     | …    | Stripe  | fintech  | 94.8      | Strong Yes     | […] |
…
```

---

## The Fit-Score Rubric

The Fit Evaluator scores **five dimensions**, each on 0–100, then computes a weighted total:

| Dimension | Weight | What it measures |
|---|---|---|
| Technical Skills Match | 35% | Do the JD's required tools, frameworks, and languages appear in the CV? |
| Experience Level | 25% | Do years and seniority match (e.g. "5+ years senior")? |
| Domain Knowledge | 20% | Does the candidate have industry / problem-space exposure? |
| Education & Research | 10% | Degree level, publications, certifications relative to JD requirements. |
| Soft Skills & Leadership | 10% | Mentoring, ownership, cross-functional work, communication. |

Score interpretation:

| Score | Recommendation |
|---|---|
| 90–100 | Strong Yes |
| 75–89 | Yes |
| 60–74 | Maybe |
| < 60 | No |

The agent is explicitly instructed **not to inflate** scores — full marks require every criterion to be evidenced in the CV.

---

## Adding or Editing Jobs in the Library

`data/job_descriptions.json` has the shape:

```json
{
  "jobs": [
    {
      "id":          "01",
      "title":       "Senior ML Engineer",
      "company":     "Stripe",
      "industry":    "fintech / payments",
      "location":    "San Francisco, CA (hybrid)",
      "seniority":   "senior",
      "description": "## About Stripe\n…full Markdown JD…"
    }
  ]
}
```

To add a job:
1. Pick an unused `id` (zero-padded two-digit string is the convention).
2. Append a new object to `jobs[]` with all fields filled in.
3. Re-run `python main.py` (it processes all jobs in the file).

Or run only the new job:

```bash
python main.py --only 11
```

---

## Customising the Project

### Swap the candidate CV
Replace `data/ml_engineer_cv.md` with your own Markdown CV. Phase A will pick it up automatically.

### Swap the model
Edit `.env`:
```
OPENAI_MODEL_NAME=gpt-4o    # higher quality, ~10–15× cost
```

### Tune temperatures
`get_llm()` in `src/agents.py` controls the analytical agents (default `0.2`). The CV Tailor and Cover Letter Writer use a separate creative LLM at `0.6`. Adjust as needed.

### Swap the rubric
Edit the rubric weights in:
- `fit_evaluator.backstory` (`src/agents.py`) — keeps the rubric in every reasoning step.
- The dimension list in `evaluate_fit_task.description` (`src/tasks.py`) — what the task explicitly asks for.

### Add a real web-search tool
Replace `JobDescriptionLoaderTool` with a `crewai_tools` web-search tool to pull live JDs.

### Run hierarchically instead of sequentially
In `src/crew.py`, change `Process.sequential` → `Process.hierarchical` and add a `manager_llm`. Useful when task order is open-ended.

### Enable cross-run memory
Set `memory=True` on the `Crew(...)` calls in `src/crew.py`. CrewAI uses embeddings to recall context between runs — useful if you'll iterate on the same CV against many JDs over a session.

---

## Cost & Latency

Approximate costs per **library run (10 jobs)** with `gpt-4o-mini`:
- ~5 LLM calls per job × 10 jobs + 1 parsing call ≈ **~$0.05–$0.20**.
- Wall-clock: ~3–8 minutes depending on model latency.

Custom mode (1 job): about 1/10th of that.

To cut cost during development:
- Use `--only 01` to run a single job end-to-end as a smoke test.
- Stick with `gpt-4o-mini` until prompts are stable; switch to `gpt-4o` for a final polish run.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `OPENAI_API_KEY is not set` | `.env` missing or unloaded | Create `.env` with the key, ensure `python-dotenv` is installed. |
| `fit n/a` in summary line | The agent didn't end with the strict footer | Check the per-job output for `FIT_SCORE:` / `RECOMMENDATION:`. The parser tolerates markdown bold and dashes, but a missing footer entirely will read as `n/a`. |
| Cover letter contains `[Your Name]` placeholders | Agent ignored the contact instruction | Confirm the parsed CV has a clear contact block at the top. The `cv_parser` produces a "Contact & Header" section specifically to feed this. |
| `--cv-file and --jd-file must be used together` | Only one was passed | Pass both, or neither (which triggers library mode). |
| `[ERROR] CV file not found` | Path is wrong or relative to the wrong directory | Use absolute paths or run `python main.py` from the project root. |

---

## Key Takeaways

After working through this project you should understand:

1. **Agents are personas, not just prompts.** A well-crafted backstory shapes reasoning across every step, not just the final answer.
2. **Tasks are the unit of work, not agents.** The same agent could handle multiple tasks; tasks define the *what* and *how*, agents define the *who*.
3. **Context chaining is the superpower.** `context=[task_a, task_b]` is how agents pass structured outputs forward in a sequential crew.
4. **Tools extend agents beyond generation.** File I/O, JSON lookup, API calls — anything Python can do, an agent can invoke via a tool.
5. **Two crews are sometimes better than one.** Heavy upfront work (parsing the CV) belongs in a Phase A crew run *once*. Per-iteration work (per-job evaluation) belongs in a Phase B crew run *N times*.
6. **Ethical constraints belong in the persona.** Embedding rules like *"every claim must be traceable to the CV"* in the agent's `goal` and `backstory` is far more reliable than a post-hoc filter.
7. **Make outputs machine-parseable.** A strict `FIT_SCORE:` / `RECOMMENDATION:` footer turns LLM prose into something you can sort, rank, and dashboard.
8. **`Process.sequential` is a Unix pipe.** `cv_parser | job_loader | fit_evaluator | cv_tailor | cover_letter_writer`.

---

## License

MIT — feel free to use, fork, and adapt for your own projects.

---

*Built with [CrewAI](https://docs.crewai.com) · Powered by [OpenAI](https://openai.com)*
