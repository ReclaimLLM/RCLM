"""Top-level rclm CLI entry point."""

from __future__ import annotations

import argparse
import sys

from rclm.hooks.updater import installed_version

_VALID_TOOLS = ("claude", "gemini", "codex", "generic")


def _cmd_convert_session(args: argparse.Namespace) -> None:
    from rclm.convert import convert_session

    convert_session(
        args.session_id,
        args.target_tool,
        output_path=args.output,
        include_diffs=args.include_diffs,
        max_diff_lines=args.max_diff_lines,
        force_regenerate=args.force_regenerate,
    )


def _cmd_recall_result(args: argparse.Namespace) -> None:
    from rclm.hooks.recallable_artifacts import RecallableArtifactStore

    result = RecallableArtifactStore().recall(
        args.session_id,
        args.handle,
        start=args.start,
        end=args.end,
    )
    if result is None:
        raise SystemExit("artifact not found or requested range is invalid")
    sys.stdout.write(result.text)


def _cmd_lookup(args: argparse.Namespace) -> None:
    from rclm.lookup import run_lookup

    status, result = run_lookup(
        args.lookup_mode,
        query=args.query,
        scope=args.scope,
        file=getattr(args, "file", None),
        start=getattr(args, "start", None),
        end=getattr(args, "end", None),
    )
    stream = sys.stderr if status == 2 else sys.stdout
    stream.write(result)
    if status:
        raise SystemExit(status)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rclm",
        description="ReclaimLLM — capture, store, and search your LLM sessions",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"rclm {installed_version()}",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    # ── convert-session ───────────────────────────────────────────────────────
    cs = subparsers.add_parser(
        "convert-session",
        help="Export a session as a context document for another AI tool",
        description=(
            "Fetch a captured session and produce a markdown context document "
            "suitable for continuing work in a different AI coding tool."
        ),
    )
    cs.add_argument("session_id", help="Session UUID (from reclaimllm.com or rclm list)")
    cs.add_argument(
        "target_tool",
        choices=_VALID_TOOLS,
        help="Target tool format: claude (CLAUDE.md), gemini (.gemini), codex (AGENTS.md), generic",
    )
    cs.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        default=None,
        help=(
            "Write output to FILE instead of stdout. "
            "Defaults: CLAUDE.md, .gemini, AGENTS.md, context.md depending on target_tool."
        ),
    )
    cs.add_argument(
        "--no-diffs",
        dest="include_diffs",
        action="store_false",
        default=True,
        help="Omit unified diffs from the output",
    )
    cs.add_argument(
        "--max-diff-lines",
        type=int,
        default=50,
        metavar="N",
        help="Maximum lines of diff to include per file (default: 50, range: 10-200)",
    )
    cs.add_argument(
        "--force-regenerate",
        action="store_true",
        default=False,
        help="Force LLM regeneration even when existing annotations are available",
    )
    cs.set_defaults(func=_cmd_convert_session)

    recall = subparsers.add_parser(
        "recall-result",
        help="Read an exact character range from a locally evicted tool result",
    )
    recall.add_argument("session_id")
    recall.add_argument("handle")
    recall.add_argument("--start", type=int, default=0)
    recall.add_argument("--end", type=int, default=None)
    recall.set_defaults(func=_cmd_recall_result)

    lookup = subparsers.add_parser(
        "lookup", help="Find repository paths, literal matches, or bounded source excerpts"
    )
    modes = lookup.add_subparsers(dest="lookup_mode", required=True)
    files = modes.add_parser("files", help="List files by filename glob")
    files.add_argument("query", metavar="GLOB")
    matches = modes.add_parser("matches", help="List files containing a literal")
    matches.add_argument("query", metavar="LITERAL")
    excerpt = modes.add_parser("excerpt", help="Show numbered source around a literal or range")
    excerpt.add_argument("query", metavar="LITERAL", nargs="?")
    excerpt.add_argument("--file", help="Repository-relative path for an exact excerpt")
    excerpt.add_argument("--start", type=int, help="First line of the excerpt (one-based)")
    excerpt.add_argument("--end", type=int, help="Last line of the excerpt (inclusive)")
    for mode_parser in (files, matches, excerpt):
        mode_parser.add_argument("--scope", default=".", help="Directory relative to the repo root")
        mode_parser.set_defaults(func=_cmd_lookup)

    # ─────────────────────────────────────────────────────────────────────────

    args = parser.parse_args()

    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()
        sys.exit(0)
