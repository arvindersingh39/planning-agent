"""Command line: `council plan | resume | triage | decide | init`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import Council, decide
from .config import CouncilConfig, apply_models_file, load_config, load_dotenv
from .llm import AgentError
from .prompts import DOMAIN_PRESETS
from .templates import COUNCIL_TOML, MODELS_TOML, RESEARCH_PROFILE


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="Path to council.toml (default: ./council.toml if present).")
    p.add_argument("--models", help="Path to models.toml (default: next to council.toml, or ./models.toml).")
    p.add_argument("-i", "--interactive", action="store_true", help="Ask you questions during the run.")
    p.add_argument("-q", "--quiet", action="store_true", help="Only print the final summary.")
    p.add_argument("--batch", action="store_true", help="Economy mode: Message Batches API at 50%% price; much slower.")
    p.add_argument("--no-web", action="store_true", help="Disable web search.")
    p.add_argument("--max-rounds", type=int, help="Round limit (on resume: extra rounds allowed).")
    p.add_argument("--max-cost", type=float, help="Estimated cost limit in USD (on resume: extra spend allowed).")
    p.add_argument("--domain", choices=sorted(DOMAIN_PRESETS), help="Domain checklist for the validity and math critics.")
    p.add_argument("--out", help="Output folder for runs (default: runs/).")
    p.add_argument("--provider", help="Run every agent on this provider (e.g. openrouter).")
    p.add_argument("--model", help="Run every agent on this model (e.g. an OpenRouter id like 'vendor/model').")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="council", description="Plan research tools with a debating council of agents.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="Debate a plan for one problem and write PLAN.md.")
    p.add_argument("problem", nargs="?", help="The problem, as text.")
    p.add_argument("--problem-file", help="Read the problem from a file (e.g. a triage pick).")
    p.add_argument("-c", "--context", action="append", default=[], help="File or folder to attach (repeatable).")
    _common(p)

    r = sub.add_parser("resume", help="Continue a run: answer questions, add feedback, allow more rounds.")
    r.add_argument("run_dir")
    r.add_argument("--feedback", action="append", default=[], help="Your correction or preference; becomes a blocking issue.")
    _common(r)

    t = sub.add_parser("triage", help="Rank ideas and recommend which to plan.")
    t.add_argument("ideas_file", nargs="?", help="Markdown file: '## Idea' blocks or a bullet list.")
    t.add_argument("--generate", type=int, default=0, help="Have the agent propose N ideas for --problem.")
    t.add_argument("--problem", default="", help="Problem statement for --generate.")
    t.add_argument("--profile", help="Your research profile (default: ./research_profile.md).")
    t.add_argument("--decisions", default="decisions.jsonl", help="Where your past picks are stored.")
    _common(t)

    d = sub.add_parser("decide", help="Record which triaged idea you picked, so triage learns your taste.")
    d.add_argument("triage_dir")
    d.add_argument("--pick", type=int, required=True, help="Rank number in TRIAGE.md.")
    d.add_argument("--reason", default="", help="One line on why.")
    d.add_argument("--decisions", default="decisions.jsonl")

    dr = sub.add_parser("doctor", help="Show which model each agent uses and what it supports; --live tests each one.")
    dr.add_argument("--config")
    dr.add_argument("--models", help="Path to models.toml.")
    dr.add_argument("--provider", help="Check as if every agent ran on this provider.")
    dr.add_argument("--model", help="Check as if every agent ran on this model.")
    dr.add_argument("--live", action="store_true", help="Send one tiny request per model (costs a fraction of a cent).")

    i = sub.add_parser("init", help="Write models.toml, council.toml and research_profile.md templates here.")
    i.add_argument("--force", action="store_true")
    return parser


def _config(args):
    snapshot = Path(args.run_dir) / "config.json" if args.command == "resume" else None
    if snapshot is not None and not args.config and snapshot.exists():
        cfg = CouncilConfig.from_dict(json.loads(snapshot.read_text()))  # resume with the run's own settings...
        models = Path(args.models) if args.models else Path("models.toml")
        if models.exists():  # ...but with the models you currently have in models.toml
            apply_models_file(cfg, models)
    else:
        cfg = load_config(args.config, args.models)
    if args.batch:
        cfg.batch = True
    if args.no_web:
        cfg.web = False
    if args.max_rounds is not None:
        cfg.max_rounds = args.max_rounds
    if args.max_cost is not None:
        cfg.max_cost_usd = args.max_cost
    if args.domain:
        cfg.domain = args.domain
    if args.out:
        cfg.output_dir = args.out
    if args.provider or args.model:
        cfg.use_everywhere(args.provider, args.model)
    return cfg


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()  # API keys from ./.env, if present (existing environment variables win)

    if args.command == "init":
        for name, text in (("models.toml", MODELS_TOML), ("council.toml", COUNCIL_TOML), ("research_profile.md", RESEARCH_PROFILE)):
            path = Path(name)
            if path.exists() and not args.force:
                print(f"{name} exists; skipped (use --force to overwrite)")
                continue
            path.write_text(text)
            print(f"wrote {name}")
        return 0

    if args.command in ("plan", "resume", "triage", "doctor"):
        try:
            _ = load_config(getattr(args, "config", None), getattr(args, "models", None))
        except ValueError as exc:  # a typo in models.toml / council.toml: say so plainly
            print(f"Config error: {exc}", file=sys.stderr)
            return 2

    if args.command == "decide":
        picked = decide(args.triage_dir, args.pick, args.reason, args.decisions)
        print(f"Recorded: picked '{picked}'.")
        return 0

    if args.command == "doctor":
        dcfg = load_config(args.config, args.models)
        if args.provider or args.model:
            dcfg.use_everywhere(args.provider, args.model)
        council = Council(dcfg)
        print("\n".join(council.doctor(live=args.live)))
        return 0

    cfg = _config(args)
    council = Council(cfg, interactive=args.interactive, quiet=args.quiet)
    try:
        if args.command == "plan":
            problem = Path(args.problem_file).read_text() if args.problem_file else args.problem
            if not problem:
                print("Give a problem as text or with --problem-file.", file=sys.stderr)
                return 2
            result = council.plan(problem, args.context)
        elif args.command == "resume":
            result = council.resume(args.run_dir, args.feedback)
        else:  # triage
            if not args.ideas_file and not args.generate:
                print("Give an ideas file, or --generate N --problem '...'.", file=sys.stderr)
                return 2
            council.triage(ideas_file=args.ideas_file, generate=args.generate, problem=args.problem,
                           profile=args.profile, decisions=args.decisions)
            return 0
    except AgentError as exc:
        print(f"\nStopped: {exc}\nProgress is saved; fix the cause and run `council resume <run folder>`.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Progress up to the last completed round is saved; use `council resume`.", file=sys.stderr)
        return 130
    return 0 if result.status == "converged" else 3


if __name__ == "__main__":
    sys.exit(main())
