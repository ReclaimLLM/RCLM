"""Top-level rclm CLI entry point."""

from __future__ import annotations

import argparse
import sys

from rclm.hooks.updater import installed_version

_VALID_TOOLS = ("claude", "gemini", "codex", "generic")


def _config_mechanisms() -> tuple[str, ...]:
    from rclm import _config

    return _config.COMPRESSION_MECHANISMS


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


def _cmd_compression(args: argparse.Namespace) -> None:
    from rclm import _config

    cfg = _config.load()
    action = args.compression_action
    if action == "set":
        overrides = _config.member_overrides(cfg)
        overrides[args.mechanism] = args.mode
        _config.patch(compression_overrides=overrides)
        cfg = _config.load()
    elif action == "reset":
        overrides = _config.member_overrides(cfg)
        if args.mechanism:
            overrides.pop(args.mechanism, None)
        else:
            overrides = {}
        _config.patch(compression_overrides=overrides)
        cfg = _config.load()

    policy = _config.effective_hook_policy(cfg)
    remote = cfg.get("org_hook_policy")
    has_org = isinstance(remote, dict) and bool(remote)
    print("Mechanism              Mode      Source")
    for name in _config.COMPRESSION_MECHANISMS:
        entry = policy.mechanisms[name]
        print(f"{name:<22} {entry['mode']:<9} {entry['source']}")
    if has_org and not policy.allow_member_overrides:
        print("\nYour organization does not allow local overrides; the org policy decides.")
        if action == "set" and cfg.get("compression_overrides"):
            print("Your saved overrides are kept but ignored until the admin allows them.")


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


def _cmd_mcp(args: argparse.Namespace) -> None:
    from rclm.mcp_server import main as mcp_main

    argv = ["--profile", args.profile] if args.profile is not None else []
    mcp_main(argv)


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

    comp = subparsers.add_parser(
        "compression",
        help="Show or set per-mechanism compression modes (org policy may override)",
    )
    comp_sub = comp.add_subparsers(dest="compression_action", required=True)
    comp_sub.add_parser("show", help="List effective modes and where each comes from")
    comp_set = comp_sub.add_parser("set", help="Set a mechanism to off, observe or enforce")
    comp_set.add_argument("mechanism", choices=_config_mechanisms())
    comp_set.add_argument("mode", choices=("off", "observe", "enforce"))
    comp_reset = comp_sub.add_parser("reset", help="Clear one or all local overrides")
    comp_reset.add_argument("mechanism", nargs="?", choices=_config_mechanisms())
    for action_parser in (comp, comp_sub.choices["show"], comp_set, comp_reset):
        action_parser.set_defaults(func=_cmd_compression)

    mcp_cmd = subparsers.add_parser(
        "mcp",
        help="Run the ReclaimLLM MCP server over stdio",
    )
    mcp_cmd.add_argument(
        "--profile",
        choices=("runtime", "full", "analytics"),
        default=None,
        help="MCP tool profile to expose (default: $RCLM_MCP_PROFILE or runtime)",
    )
    mcp_cmd.set_defaults(func=_cmd_mcp)

    # ─────────────────────────────────────────────────────────────────────────

    args = parser.parse_args()

    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()
        sys.exit(0)
