"""
CLI entry point for Dscribe.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="dscribe",
        description="Agentic AI Discharge Summary Generator",
    )
    parser.add_argument(
        "patient_id",
        help="Patient identifier (used in output filenames)",
    )
    parser.add_argument(
        "pdf_paths",
        nargs="+",
        help="One or more paths to patient PDF files",
    )
    parser.add_argument(
        "--patient-dir",
        help="Directory containing patient PDFs (alternative to listing files)",
    )
    args = parser.parse_args()

    pdf_paths: list[str] = []
    if args.patient_dir:
        d = Path(args.patient_dir)
        if not d.exists():
            print(f"ERROR: Directory not found: {d}", file=sys.stderr)
            sys.exit(1)
        pdf_paths = [str(p) for p in d.rglob("*.pdf")]
        if not pdf_paths:
            print(f"ERROR: No PDFs found in {d}", file=sys.stderr)
            sys.exit(1)
    else:
        pdf_paths = args.pdf_paths

    from dscribe.agent.graph import run_agent

    final_state = run_agent(args.patient_id, pdf_paths)

    output_paths = final_state.get("output_paths", {})
    if output_paths:
        print("\n✅ Outputs written:")
        for name, path in output_paths.items():
            print(f"   {name}: {path}")
    else:
        print("\n⚠️  No outputs were written. Check logs for errors.")
        sys.exit(1)
