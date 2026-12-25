"""Command-line entry point for TalentIQ v2 (extract and score)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from backend.config import load_scoring_config
from backend.layers.evaluator import ScoreResult, score
from backend.layers.extractor import extract_resume
from backend.layers.gate import check_integrity
from backend.layers.ingest import ALLOWED_EXTENSIONS, IngestError, ingest_file
from backend.layers.jd_analyzer import analyze_jd
from backend.layers.normalizer import Taxonomy, normalize_extraction
from backend.layers.signals import build_candidate_features
from backend.layers.verifier import verify_claims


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

    tax = Taxonomy.from_json()
    result = extract_resume(ingest, llm_mode=args.llm_mode)
    norm = normalize_extraction(result.extraction, taxonomy=tax)
    ver = verify_claims(result.extraction, norm, ingest.source_text, taxonomy=tax)

    out = {
        "status": result.status,
        "source": result.source,
        "stats": {**result.stats, **ver.stats},
        "flags": [f.model_dump() for f in [*gate.flags, *result.flags, *ver.flags]],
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
            "emerging_skills": [e.model_dump() for e in norm.emerging_skills],
        },
        "verified_skills": [
            {
                "raw": s.raw,
                "canonical_id": s.canonical_id,
                "proof_level": s.proof_level,
                "implied": s.implied,
                "claimed_in": s.claimed_in,
            }
            for s in ver.skills
        ],
        "extraction": result.extraction.model_dump(),
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    resumes_dir = Path(args.resumes_dir)
    jd_path = Path(args.jd_file)
    if not resumes_dir.is_dir():
        print(f"Error: resumes_dir not found: {resumes_dir}", file=sys.stderr)
        return 1
    if not jd_path.is_file():
        print(f"Error: jd_file not found: {jd_path}", file=sys.stderr)
        return 1

    tax = Taxonomy.from_json()
    cfg = load_scoring_config()
    jd = analyze_jd(jd_path.read_text(encoding="utf-8"), taxonomy=tax)
    jd_skill_ids = {r.canonical_id for r in jd.requirements if r.canonical_id}

    files = sorted(
        p
        for p in resumes_dir.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
    )

    ranked: list[tuple[str, str, ScoreResult]] = []
    blocked: list[tuple[str, list[str]]] = []
    errors: list[tuple[str, str]] = []

    for path in files:
        cid = hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:10]
        try:
            ingest = ingest_file(path)
        except IngestError as exc:
            errors.append((path.name, str(exc)))
            continue

        gate = check_integrity(ingest)
        if gate.status == "blocked":
            reasons = list(dict.fromkeys(f.id for f in gate.flags if f.severity == "critical"))
            blocked.append((path.name, reasons))
            continue

        ext = extract_resume(ingest, llm_mode=args.llm_mode)
        norm = normalize_extraction(ext.extraction, taxonomy=tax)
        ver = verify_claims(
            ext.extraction,
            norm,
            ingest.source_text,
            taxonomy=tax,
            config=cfg,
            jd_skill_ids=jd_skill_ids,
        )
        features = build_candidate_features(
            cid,
            ext.extraction,
            ver,
            norm,
            ingest.source_text,
            gate_flags=gate.flags,
            extraction_flags=ext.flags,
            extraction_stats=ext.stats,
            status=ext.status,
        )
        res = score(features, jd, cfg, taxonomy=tax)
        ranked.append((path.name, features.status, res))

    ranked.sort(key=lambda item: item[2].final_score, reverse=True)

    print(
        f"JD: {jd.title or jd_path.name} | Requirements: {len(jd.requirements)} "
        f"| Files: {len(files)}"
    )
    print("-" * 86)
    print(f"{'Rank':<5} {'File':<28} {'Score':>6} {'Tier':<9} {'Status':<9} Breakdown")
    print("-" * 86)
    for idx, (fname, status, res) in enumerate(ranked, start=1):
        parts = ", ".join(f"{it.component}={it.points:+g}" for it in res.items)
        print(
            f"{idx:<5} {fname[:28]:<28} {res.final_score:>6.2f} "
            f"{res.tier:<9} {status:<9} {parts}"
        )

    if blocked:
        print("\nBlocked (excluded from ranking):")
        for fname, reasons in blocked:
            print(f"  - {fname}: {', '.join(reasons)}")

    if errors:
        print("\nSkipped (ingest error):")
        for fname, err in errors:
            print(f"  - {fname}: {err}")

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="backend.cli", description="TalentIQ v2 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    extract_p = sub.add_parser("extract", help="Run a single resume through L0-L4")
    extract_p.add_argument("resume_file", help="Path to a PDF, DOCX, or TXT resume")
    extract_p.add_argument(
        "--llm-mode",
        choices=["live", "cache_only", "off"],
        default=None,
        help="Override LLM_MODE env var",
    )
    extract_p.set_defaults(func=_cmd_extract)

    score_p = sub.add_parser(
        "score", help="Score and rank all resumes in a directory against a JD"
    )
    score_p.add_argument("resumes_dir", help="Directory containing resume files")
    score_p.add_argument("jd_file", help="Path to job description text file")
    score_p.add_argument(
        "--llm-mode",
        choices=["live", "cache_only", "off"],
        default=None,
        help="Override LLM_MODE env var",
    )
    score_p.set_defaults(func=_cmd_score)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
