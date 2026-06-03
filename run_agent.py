#!/usr/bin/env python
"""
run_agent.py – Top-level convenience script to run the Dscribe agent.

Usage:
    python run_agent.py --patient-dir patient_data/patient_2 --patient-id patient_2
    python run_agent.py --patient-id patient_2 path/to/file1.pdf path/to/file2.pdf

Ensure OPENAI_API_KEY (or other provider keys) are set in .env or environment.
"""

from __future__ import annotations

import argparse
import sys
import logging
from pathlib import Path

# ── Add src/ to path so imports work without installing the package ────────────
sys.path.insert(0, str(Path(__file__).parent / "src"))


def setup_logging(level: str = "INFO") -> None:
    import structlog

    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(),
    )
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO))


def find_pdfs(patient_dir: str) -> list[str]:
    d = Path(patient_dir)
    if not d.exists():
        raise FileNotFoundError(f"Patient directory not found: {d}")
    pdfs = sorted(d.rglob("*.pdf"))
    return [str(p) for p in pdfs]


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="run_agent.py",
        description="Dscribe – Agentic Discharge Summary Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_agent.py --patient-id patient_2 --patient-dir patient_data/patient_2
  python run_agent.py --patient-id patient_2 patient_data/patient_2/patient_2_notes.pdf
        """,
    )
    parser.add_argument(
        "--patient-id",
        required=True,
        help="Unique patient identifier (used in output filenames)",
    )
    parser.add_argument(
        "--patient-dir",
        help="Directory containing patient PDFs (scanned recursively)",
    )
    parser.add_argument(
        "pdf_paths",
        nargs="*",
        help="Individual PDF file paths (alternative to --patient-dir)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity",
    )
    args = parser.parse_args()

    setup_logging(args.log_level)

    # Collect PDF paths
    pdf_paths: list[str] = []
    if args.patient_dir:
        try:
            pdf_paths = find_pdfs(args.patient_dir)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(1)
    elif args.pdf_paths:
        pdf_paths = args.pdf_paths
    else:
        parser.error("Provide either --patient-dir or one or more pdf_paths.")

    if not pdf_paths:
        print(f"ERROR: No PDF files found.", file=sys.stderr)
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Dscribe Discharge Summary Agent")
    print(f"  Patient ID : {args.patient_id}")
    print(f"  PDFs       : {len(pdf_paths)}")
    for p in pdf_paths:
        print(f"    - {p}")
    print(f"{'='*60}\n")

    from dscribe.config import settings
    if not settings.active_api_key():
        print(
            f"ERROR: No API key found for active provider ({settings.llm_provider}).\n"
            f"Please set OPENAI_API_KEY, ANTHROPIC_API_KEY, or GOOGLE_API_KEY.",
            file=sys.stderr
        )
        sys.exit(1)

    from dscribe.agent.graph import run_agent

    try:
        final_state = run_agent(args.patient_id, pdf_paths)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.", file=sys.stderr)
        sys.exit(130)

    # ── Print summary ──────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  Agent Completed")
    print(f"  Iterations  : {final_state.get('iteration_count', 0)}")
    print(f"  Diagnoses   : {len(final_state.get('diagnoses', []))}")
    print(f"  Conflicts   : {len(final_state.get('conflicts', []))}")
    print(f"  Flags       : {len(final_state.get('clinician_flags', []))}")
    print(f"  Errors      : {len(final_state.get('errors', []))}")
    print(f"{'='*60}")

    output_paths = final_state.get("output_paths", {})
    if output_paths:
        print("\n[SUCCESS] Outputs written:")
        for name, path in output_paths.items():
            print(f"   [{name:20s}]  {path}")
    else:
        print("\n[WARNING] No outputs written. Errors:")
        for err in final_state.get("errors", []):
            print(f"   - {err}")
        sys.exit(1)

    errors = final_state.get("errors", [])
    if errors:
        print(f"\n[WARNING] {len(errors)} non-fatal errors during processing:")
        for err in errors:
            print(f"   - {err}")

    flags = final_state.get("clinician_flags", [])
    critical = [f for f in flags if f.severity == "critical"]
    if critical:
        print(f"\n[ALERT] {len(critical)} CRITICAL clinician flags require immediate attention.")
        for f in critical:
            print(f"   [{f.related_section}] {f.description[:80]}")

    print()


if __name__ == "__main__":
    main()
