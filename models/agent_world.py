#!/usr/bin/env python3
"""
models/agent_world.py - Prime Frontier Agent World Orchestrator

Turns math_researcher.py's single-shot inquiry into a persistent, self-directed,
multi-domain mathematical research world across 10 number-theory domains:

  Explorer    -> picks the least-explored research domain without repeating a
                 domain within the same batch (`knowledge_base.select_next_domain`)
  Conjecturer -> queries a mathematical reasoning model for a novel conjecture
                 grounded in freshly harvested empirical data + Domain Memory
  Skeptic     -> enforces AST anti-tautology + Null-Baseline gates, executes the
                 verification script, self-repairs broken code, and runs 1-step
                 Scientific Refinement on falsified hypotheses
  Archivist   -> saves the verdict to outputs/conjectures.json and updates
                 outputs/knowledge_base.json
"""

import argparse
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import knowledge_base as kb
from core.domains import list_domain_ids
from models.math_researcher import run_hypothesis_cycle
from models.llm_client import load_api_key


_FATAL_API_ERROR_MARKERS = (
    "http 401",
    "http 402",
    "http 403",
    "key limit exceeded",
    "insufficient credits",
    "invalid api key",
    "unauthorized",
)


def _is_fatal_api_error(error_msg: str) -> bool:
    """Return True if an API error indicates an auth, quota, or billing failure that will repeat."""
    text = str(error_msg or "").lower()
    return any(marker in text for marker in _FATAL_API_ERROR_MARKERS)


def run_world(
    cycles: int,
    sleep_s: float,
    model_aliases,
    domain_id=None,
    max_repairs: int = 2,
    temperature: float = 0.55,
) -> dict:
    has_api_key = bool(load_api_key())
    if not has_api_key:
        print("=" * 72)
        print("PRIME FRONTIER AGENT WORLD -- DRY RUN (no OPENROUTER_API_KEY set)")
        print("Domain rotation and knowledge-base bookkeeping will still run each")
        print("cycle, but no real conjectures can be generated without an API key.")
        print("Set OPENROUTER_API_KEY (env var or config/.env) to go live.")
        print("=" * 72)

    model_cycle = itertools.cycle(model_aliases)
    state = kb.load_state()
    domains = list_domain_ids()
    prior_attempts = sum(d.get("attempts", 0) for d in state["domains"].values())
    print(f"[world] Known domains ({len(domains)}): {', '.join(domains)}")
    print(f"[world] Prior attempts recorded in knowledge base: {prior_attempts}")
    print(f"[world] Speculation Temperature set to: {temperature}")

    completed = 0
    produced = 0
    failed = 0
    fatal_error = None
    visited_in_batch = []
    try:
        for i in range(1, cycles + 1):
            model_alias = next(model_cycle)
            if domain_id:
                chosen_domain = domain_id
            else:
                if len(visited_in_batch) >= len(domains):
                    visited_in_batch.clear()
                chosen_domain = kb.select_next_domain(state, domains, exclude=visited_in_batch)
                visited_in_batch.append(chosen_domain)

            print(f"\n=== Cycle {i}/{cycles} | domain={chosen_domain} | model={model_alias} | T={temperature} ===")
            try:
                rec = run_hypothesis_cycle(
                    model_alias=model_alias,
                    domain_id=chosen_domain,
                    max_repairs=max_repairs,
                    temperature=temperature,
                )
            except Exception as e:
                print(f"[world] Cycle {i} crashed unexpectedly: {e}")
                rec = {"success": False, "error": str(e)}

            state = kb.load_state()
            completed += 1
            if rec and rec.get("success", True) is not False:
                produced += 1
                print(f"[world] -> {rec.get('name')}: {rec.get('verdict')}")
            else:
                failed += 1
                err_text = str((rec or {}).get("error") or "")
                print(f"[world] -> cycle did not produce a conjecture: {err_text}")
                if has_api_key and _is_fatal_api_error(err_text):
                    fatal_error = err_text
                    print(
                        f"::error::Prime Frontier fatal API error on cycle {i}/{cycles} "
                        f"— aborting remaining cycles: {err_text}"
                    )
                    break

            if i < cycles and sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print(f"\n[world] Interrupted by user after {completed}/{cycles} cycles. State is saved incrementally.")

    print("\n[world] Run complete. Knowledge base summary:")
    summary = kb.summarize(state)
    for d in domains:
        s = summary["domains"].get(d, {"attempts": 0, "supported": 0, "falsified": 0, "errors": 0, "timeout": 0, "duplicates": 0})
        print(
            f"  {d:24s} attempts={s['attempts']:3d} supported={s['supported']:2d} "
            f"falsified={s['falsified']:2d} errors={s['errors']:2d} timeout={s['timeout']:2d} "
            f"duplicates={s['duplicates']:2d}"
        )
    print(f"  {'TOTAL':24s} {summary['totals']}")
    print(f"[world] Confirmed laws so far: {summary['confirmed_laws_count']}")

    return {
        "completed": completed,
        "produced": produced,
        "failed": failed,
        "fatal_error": fatal_error,
        "dry_run": not has_api_key,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prime Frontier autonomous agent world orchestrator")
    parser.add_argument("--cycles", type=int, default=5, help="Number of research cycles to run")
    parser.add_argument("--sleep", type=float, default=5.0, help="Seconds to sleep between cycles")
    parser.add_argument(
        "--models",
        type=str,
        default="sonnet,glm,deepseek",
        help="Comma-separated model aliases to rotate through (sonnet,glm,deepseek,r1,qwen_math,qwen3,mimo,haiku)",
    )
    parser.add_argument("--domain", type=str, default=None, help="Pin every cycle to one domain id")
    parser.add_argument("--max-repairs", type=int, default=2, help="Max self-repair attempts per broken script")
    parser.add_argument("--temperature", type=float, default=0.55, help="Sampling temperature (default: 0.55)")
    args = parser.parse_args()

    result = run_world(
        cycles=args.cycles,
        sleep_s=args.sleep,
        model_aliases=[m.strip() for m in args.models.split(",") if m.strip()],
        domain_id=args.domain,
        max_repairs=args.max_repairs,
        temperature=args.temperature,
    )

    if not result["dry_run"]:
        if result["fatal_error"]:
            print(
                f"[world] Exiting non-zero due to fatal API error after {result['completed']}/{args.cycles} "
                f"cycle(s) ({result['produced']} produced, {result['failed']} failed)."
            )
            sys.exit(1)
        if args.cycles > 0 and result["produced"] == 0:
            print(
                f"::error::Prime Frontier produced 0 conjectures across {args.cycles} live cycles "
                f"({result['failed']} failed)."
            )
            sys.exit(1)


if __name__ == "__main__":
    main()
