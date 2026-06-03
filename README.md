# Dscribe – Agentic Discharge Summary Generator

> **Clinical safety first.** This system never fabricates information, never
> silently resolves conflicts, and always escalates uncertainty to a clinician.
> All output is a **draft for clinician review** and must never be used as a
> finalized clinical document.

---

## Overview

Dscribe is an agentic AI system that reads raw patient-note PDFs and generates a
structured, evidence-backed discharge summary draft for clinician review. It uses
a genuine **LangGraph agent loop** where an LLM planner dynamically decides which
tool to invoke next — tool ordering is never hardcoded.

### Key Safety Guarantees

| Rule | Implementation |
|------|----------------|
| Never fabricate | All facts require an evidence snippet + source + page number |
| Never infer diagnoses | Extraction prompt explicitly prohibits inference |
| Never resolve conflicts | Conflicts are preserved with both sources; flagged for clinician |
| Never fill in pending results | Pending items are listed as `PENDING` with no estimated value |
| Never choose a winner in conflicts | Both sides preserved; `CLINICIAN REVIEW REQUIRED` on every conflict |

---

## Architecture

```
START
  │
  ▼
[planner] ──(LLM decides next action)──► [read_pdfs]
     ▲                                         │
     │◄────────────────────────────────────────┘
     │
     ├──► [extract_demographics]
     ├──► [extract_diagnoses]
     ├──► [extract_medications]
     ├──► [extract_clinical_data]
     ├──► [reconcile_medications]
     ├──► [detect_conflicts]
     ├──► [detect_pending_results]
     ├──► [generate_flags]
     ├──► [generate_summary]
     │
     └──► [write_outputs] ──► END
```

- Every tool node returns to the planner after completing.
- The planner sees the full state summary and decides the next step.
- Maximum **20 iterations** hard cap — the agent always terminates.

### Tools

| Tool | Purpose |
|------|---------|
| `pdf_reader` | Extract text from PDFs; OCR via vision LLM for scanned pages |
| `diagnosis_extractor` | Extract explicitly stated diagnoses only |
| `medication_extractor` | Extract admission/discharge meds, demographics, clinical data |
| `reconciliation` | Detect medication adds/removes/changes; flag undocumented reasons |
| `conflict_detector` | Find factual contradictions across notes; never auto-resolve |
| `pending_results` | Identify outstanding labs/cultures/imaging |
| `escalation` | Generate clinician flags for all missing/uncertain/conflicting data |

---

## Quick Start

### Prerequisites

- Python 3.11+
- API key for at least one LLM provider (OpenAI, Anthropic, or Google)

### Setup

```bash
# Clone / navigate to the repo
cd Dscribe

# Install dependencies (recommend using uv)
pip install -e ".[dev]"
# Or with uv:
uv pip install -e ".[dev]"

# Configure environment
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY (or ANTHROPIC_API_KEY / GOOGLE_API_KEY)
```

### Run the Agent

```bash
# Against the provided patient PDF
python run_agent.py --patient-id patient_2 --patient-dir patient_data/patient_2

# Or specify PDF files directly
python run_agent.py --patient-id patient_2 patient_data/patient_2/patient_2_notes.pdf

# With verbose logging
python run_agent.py --patient-id patient_2 --patient-dir patient_data/patient_2 --log-level DEBUG
```

### Choose LLM Provider

In `.env`:

```env
# OpenAI (default, recommended — supports vision for scanned PDFs)
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o

# Anthropic
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-3-5-sonnet-20241022

# Google Gemini (most efficient for scanned PDFs — uploads entire PDF)
LLM_PROVIDER=google
GOOGLE_API_KEY=AIza...
GOOGLE_MODEL=gemini-2.0-flash
```

> **Tip for scanned PDFs**: Use `LLM_PROVIDER=google` — Gemini can ingest the
> entire PDF file directly, avoiding the per-page vision API call overhead.

---

## Outputs

For each patient, the agent writes:

```
outputs/<patient_id>/
  <patient_id>_summary.md        Human-readable discharge summary draft
  <patient_id>_summary.json      Structured JSON discharge summary

traces/<patient_id>/
  <patient_id>_trace.json        Full agent step trace

reports/<patient_id>/
  <patient_id>_conflicts.json    All detected conflicts
  <patient_id>_clinician_flags.json  All flags sorted by severity
```

### Sample Output Structure (Markdown)

Every confirmed fact includes evidence:

```
## Principal Diagnosis

**Diabetic Ketoacidosis**
*Evidence:* Discharge Note, p.4 – "Diagnosis: Diabetic Ketoacidosis"
*Confidence:* 100%
```

Missing fields look like:

```
**Admission Date:** ⚠️  MISSING – CLINICIAN REVIEW REQUIRED
```

Pending results look like:

```
- **Blood culture sensitivity results** `[CULTURE]` ⏳ PENDING – result not yet available
  *Evidence:* discharge_note.pdf, p.3 – "Blood culture pending at time of discharge"
```

---

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=dscribe --cov-report=term-missing

# Run a specific test file
pytest tests/test_reconciliation.py -v

# Run without LLM calls (mocked)
pytest -k "not integration"
```

Tests cover:
- All Pydantic models
- PDF ingestion and classification
- OCR fallback path
- Medication reconciliation (added/removed/changed)
- Conflict detection
- Pending result identification
- Agent loop and planner
- Failure recovery

---

## Agent Loop Design

The agent uses a **genuine re-planning loop**:

1. `planner` is called after every tool, receiving a JSON state summary
2. The planner LLM reads what's been done and what's still missing
3. It returns `{"action": "...", "reasoning": "...", "next_decision": "..."}`
4. The graph routes to the chosen tool
5. If the LLM returns an unknown action, a deterministic fallback selects the next logical step
6. Loop continues until `"done"` or max iterations reached

### Fallback Determinism

If the planner LLM fails (timeout, API error, invalid response), a rule-based fallback
inspects `completed_steps` and picks the next logical action. This ensures the agent
always makes forward progress even with LLM failures.

---

## No-Fabrication Guardrail

The system enforces no-fabrication at multiple levels:

1. **Extraction prompts** – Every extraction prompt includes explicit rules:
   _"NEVER infer, guess, or derive diagnoses not explicitly stated"_

2. **Evidence requirement** – Every `Fact` object requires `evidence_snippet`,
   `source_document`, and `page_number`. Without evidence, a fact cannot be created.

3. **Missing data handling** – Any required field that cannot be extracted is marked
   `MISSING – CLINICIAN REVIEW REQUIRED` and generates a `ClinicianFlag`.

4. **Escalation tool** – After all extraction, the escalation tool audits the state
   for every mandatory section and flags anything missing or uncertain.

---

## Handling Failures

- Every tool node is wrapped in `try/except` — a single tool failure never crashes the graph
- Failures are recorded in `state["errors"]` and generate clinician flags
- LLM calls use exponential-backoff retry (3 attempts, 1s base delay by default)
- OCR failures per page are recorded in `ExtractedDocument.extraction_errors`
- A failed PDF read returns an `ExtractedDocument` with `extraction_method="failed"`,
  triggering a critical clinician flag

---

## Limitations

1. **OCR quality** – Scanned PDF quality affects extraction accuracy. Low-quality
   scans may produce garbled text that the LLM misreads.

2. **Token limits** – Very large documents are chunked (6000-7000 chars/chunk).
   Information that spans chunk boundaries may be missed.

3. **LLM hallucination risk** – Despite strict prompts, LLMs may occasionally add
   information. Evidence requirements and human review are essential.

4. **Single-document processing** – The agent processes all pages from all PDFs.
   For very large (100+ page) records, processing time and cost increase linearly.

5. **No real-time lab lookup** – The agent cannot look up current lab reference
   ranges; it only surfaces what is documented in the notes.

---

## What We Would Do With More Time

- **Multi-document session handling** – Separate admission notes, progress notes,
  and discharge notes into typed pipelines for higher extraction precision
- **Confidence calibration** – Fine-tune confidence thresholds per document type
- **Structured lab parsing** – Dedicated lab-value parser for tabular lab results
- **ICD-10 validation** – Validate extracted ICD codes against a reference database
- **Streaming output** – Stream intermediate results so clinicians can review
  demographics while medications are still being reconciled
- **Part 2: Learning from edits** – Implement a correction-memory mechanism where
  clinician edits to drafts improve future extractions via prompt injection or
  fine-tuning (see CLAUDE.md stretch goal)

---

## Project Structure

```
Dscribe/
├── src/dscribe/
│   ├── config.py              Settings via pydantic-settings / .env
│   ├── models.py              All Pydantic models (Fact, Diagnosis, etc.)
│   ├── state.py               LangGraph AgentState TypedDict
│   ├── llm_client.py          Unified LLM client (OpenAI/Anthropic/Google)
│   ├── tools/
│   │   ├── pdf_reader.py      PDF ingestion + OCR
│   │   ├── diagnosis_extractor.py
│   │   ├── medication_extractor.py  (also demographics + clinical data)
│   │   ├── reconciliation.py
│   │   ├── conflict_detector.py
│   │   ├── pending_results.py
│   │   └── escalation.py
│   ├── agent/
│   │   ├── planner.py         LLM-driven action planner
│   │   ├── nodes.py           LangGraph node functions
│   │   └── graph.py           StateGraph wiring + runner
│   └── output/
│       ├── summary_generator.py  Markdown rendering
│       └── writer.py          File output writer
├── tests/                     pytest test suite
├── patient_data/              Input PDFs
├── outputs/                   Generated summaries
├── traces/                    Agent step traces
├── reports/                   Conflict + flag reports
├── run_agent.py               Entry point
└── pyproject.toml
```
