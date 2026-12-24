"""Minimal command-line entry point for TalentIQ v2."""

from __future__ import annotations

import argparse
import json
import sys

from backend.layers.extractor import extract_resume
from backend.layers.gate import check_integrity
from backend.layers.ingest import ingest_file
from backend.layers.normalizer import normalize_extraction


def _cmd_extract(args: argparse.Namespace) -> int:
    ingest = ingest_file(args.resume_file)
    gate = check_integrity(ingest)

    if gate.status == "blocked":
        out = {
            "status": "blocked",
            "source": "gate",
            "flags": [f.model_dump() for f in gate.flags],
        }
        print(json.dumps(out, indent=2))
        return 0

    result = extract_resume(ingest, llm_mode=args.llm_mode)
    norm = normalize_extraction(result.extraction)
    out = {
        "status": result.status,
        "source": result.source,
        "stats": result.stats,
        "flags": [f.model_dump() for f in [*gate.flags, *result.flags]],
        "counts": {
            "skills_listed": len(result.extraction.skills_listed),
            "roles": len(result.extraction.roles),
            "projects": len(result.extraction.projects),
            "education": len(result.extraction.education),
            "certifications": len(result.extraction.certifications),
            "open_source": len(result.extraction.open_source),
            "evidence": len(result.evidence),
        },
        "normalization": {
            "tier_counts": norm.tier_counts,
            "resolved": [
                {
                    "raw": s.raw,
                    "canonical_id": s.canonical_id,
                    "tier": s.tier,
                    "section": s.section,
                }
                for s in norm.skills
            ],
            "emerging_skills": [e.model_dump() for e in norm.emerging_skills],
        },
        "extraction": result.extraction.model_dump(),
    }
    print(json.dumps(out, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="backend.cli", description="TalentIQ v2 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    extract_p = sub.add_parser("extract", help="Run a single resume through L0-L3")
    extract_p.add_argument("resume_file", help="Path to a PDF, DOCX, or TXT resume")
    extract_p.add_argument(
        "--llm-mode",
        choices=["live", "cache_only", "off"],
        default=None,
        help="Override LLM_MODE env var",
    )
    extract_p.set_defaults(func=_cmd_extract)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
