#!/usr/bin/env python3
"""
Test a custom fork of mini-swe-agent against SWE-bench_Lite.

This script:
1. Clones/installs the custom mini-swe-agent fork
2. Runs it on SWE-bench_Lite (configurable subset)
3. Converts predictions to SWE-bench evaluation format
4. Runs the SWE-bench evaluation harness
5. Reports results

Usage:
    # Run on first 5 instances of SWE-bench_Lite (quick test)
    python test_mini_swe_agent.py --slice 0:5

    # Run on specific instances
    python test_mini_swe_agent.py --instance-ids sympy__sympy-20590 django__django-16379

    # Run on full lite dataset
    python test_mini_swe_agent.py --subset lite

    # Use a different model
    python test_mini_swe_agent.py --slice 0:3 --model claude-sonnet-4-20250514

    # Custom fork URL
    python test_mini_swe_agent.py --fork-url https://github.com/r33drichards/mini-swe-agent --slice 0:3

    # Skip agent run and just evaluate existing predictions
    python test_mini_swe_agent.py --predictions-only /path/to/preds.json --run-id my_run

    # Use mcp-js (JavaScript) environment instead of shell
    python test_mini_swe_agent.py --mcp-js --slice 0:5

    # Use mcp-js with custom binary path
    python test_mini_swe_agent.py --mcp-js --mcp-js-binary /path/to/mcp-v8 --slice 0:5
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str] | str, *, check: bool = True, **kwargs) -> subprocess.CompletedProcess:
    """Run a command, printing it first."""
    if isinstance(cmd, str):
        print(f"  $ {cmd}")
    else:
        print(f"  $ {' '.join(cmd)}")
    return subprocess.run(cmd, check=check, shell=isinstance(cmd, str), **kwargs)


def install_mini_swe_agent(fork_url: str, branch: str | None, install_dir: Path) -> None:
    """Clone and install the mini-swe-agent fork."""
    if install_dir.exists():
        print(f"mini-swe-agent already cloned at {install_dir}, pulling latest...")
        run_cmd(["git", "-C", str(install_dir), "pull", "--ff-only"], check=False)
    else:
        clone_cmd = ["git", "clone", fork_url, str(install_dir)]
        if branch:
            clone_cmd = ["git", "clone", "-b", branch, fork_url, str(install_dir)]
        run_cmd(clone_cmd)

    print("Installing mini-swe-agent...")
    run_cmd([sys.executable, "-m", "pip", "install", "-e", f"{install_dir}[dev]", "-q"])


def convert_preds_for_swebench(preds_json_path: Path, output_jsonl_path: Path) -> int:
    """Convert mini-swe-agent's preds.json (dict format) to SWE-bench JSONL format.

    mini-swe-agent outputs:
        { "instance_id": { "model_name_or_path": "...", "instance_id": "...", "model_patch": "..." }, ... }

    SWE-bench expects JSONL or a JSON dict keyed by instance_id.
    The SWE-bench harness already supports JSON dict format (see harness/utils.py),
    so we can pass preds.json directly. But we also create a JSONL for compatibility.

    Returns the number of predictions.
    """
    with open(preds_json_path) as f:
        preds = json.load(f)

    count = 0
    with open(output_jsonl_path, "w") as f:
        for instance_id, pred in preds.items():
            entry = {
                "instance_id": pred.get("instance_id", instance_id),
                "model_name_or_path": pred.get("model_name_or_path", "mini-swe-agent"),
                "model_patch": pred.get("model_patch", ""),
            }
            f.write(json.dumps(entry) + "\n")
            count += 1

    print(f"Converted {count} predictions to {output_jsonl_path}")
    return count


def run_mini_swe_agent(
    output_dir: Path,
    subset: str = "lite",
    split: str = "test",
    slice_spec: str = "",
    filter_spec: str = "",
    instance_ids: list[str] | None = None,
    model: str | None = None,
    workers: int = 1,
    config_path: str | None = None,
    extra_args: list[str] | None = None,
) -> Path:
    """Run mini-swe-agent on SWE-bench instances.

    Returns the path to the predictions file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "minisweagent.run.extra.swebench",
        "--subset", subset,
        "--split", split,
        "-o", str(output_dir),
        "-w", str(workers),
    ]

    if slice_spec:
        cmd.extend(["--slice", slice_spec])

    if filter_spec:
        cmd.extend(["--filter", filter_spec])
    elif instance_ids:
        # Build a regex filter that matches any of the specified instance IDs
        filter_regex = "|".join(f"^{iid}$" for iid in instance_ids)
        cmd.extend(["--filter", filter_regex])

    if model:
        cmd.extend(["-m", model])

    if config_path:
        cmd.extend(["-c", config_path])

    if extra_args:
        cmd.extend(extra_args)

    print(f"\nRunning mini-swe-agent...")
    run_cmd(cmd)

    preds_path = output_dir / "preds.json"
    if not preds_path.exists():
        print(f"ERROR: predictions file not found at {preds_path}")
        sys.exit(1)

    return preds_path


def run_swebench_evaluation(
    predictions_path: Path,
    run_id: str,
    dataset_name: str = "princeton-nlp/SWE-bench_Lite",
    split: str = "test",
    instance_ids: list[str] | None = None,
    max_workers: int = 4,
    timeout: int = 1800,
) -> dict:
    """Run SWE-bench evaluation harness on the predictions.

    Returns the evaluation results dict.
    """
    cmd = [
        sys.executable, "-m", "swebench.harness.run_evaluation",
        "--dataset_name", dataset_name,
        "--split", split,
        "--predictions_path", str(predictions_path),
        "--run_id", run_id,
        "--max_workers", str(max_workers),
        "--timeout", str(timeout),
    ]

    if instance_ids:
        cmd.extend(["--instance_ids"] + instance_ids)

    print(f"\nRunning SWE-bench evaluation...")
    run_cmd(cmd)

    # Look for results
    results_dir = Path("logs") / "run_evaluation" / run_id
    if results_dir.exists():
        print(f"\nResults saved to: {results_dir}")
    else:
        # Try alternative location
        results_dir = Path("evaluation_results") / run_id
        if results_dir.exists():
            print(f"\nResults saved to: {results_dir}")

    return {}


def print_summary(preds_path: Path, run_id: str) -> None:
    """Print a summary of the evaluation results."""
    with open(preds_path) as f:
        preds = json.load(f)

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Run ID: {run_id}")
    print(f"Total predictions: {len(preds)}")

    # Count empty patches
    empty = sum(1 for p in preds.values() if not p.get("model_patch", "").strip())
    print(f"Empty patches (no solution): {empty}")
    print(f"Non-empty patches: {len(preds) - empty}")

    # Look for grading results
    report_dir = Path("logs") / "run_evaluation" / run_id
    if not report_dir.exists():
        report_dir = Path("evaluation_results") / run_id

    if report_dir.exists():
        # Try to find and read report files
        report_files = list(report_dir.rglob("report.json"))
        resolved = 0
        total_graded = 0
        for rf in report_files:
            try:
                report = json.loads(rf.read_text())
                total_graded += 1
                if report.get("resolved", False):
                    resolved += 1
            except (json.JSONDecodeError, KeyError):
                pass

        if total_graded > 0:
            print(f"\nGraded: {total_graded}")
            print(f"Resolved: {resolved}/{total_graded} ({100 * resolved / total_graded:.1f}%)")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Test a custom mini-swe-agent fork on SWE-bench",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Agent options
    agent_group = parser.add_argument_group("Agent options")
    agent_group.add_argument(
        "--fork-url",
        default="https://github.com/r33drichards/mini-swe-agent",
        help="Git URL of the mini-swe-agent fork (default: r33drichards fork)",
    )
    agent_group.add_argument(
        "--fork-branch",
        default=None,
        help="Branch of the fork to use (default: repo default)",
    )
    agent_group.add_argument(
        "--install-dir",
        default=None,
        help="Directory to clone the fork into (default: /tmp/mini-swe-agent-fork)",
    )
    agent_group.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip cloning/installing the fork (assume already installed)",
    )
    agent_group.add_argument(
        "--model", "-m",
        default=None,
        help="Model to use (e.g., claude-sonnet-4-20250514, gpt-4o)",
    )
    agent_group.add_argument(
        "--config",
        default=None,
        help="Path to mini-swe-agent YAML config file",
    )
    agent_group.add_argument(
        "--workers", "-w",
        type=int,
        default=1,
        help="Number of parallel workers for agent inference (default: 1)",
    )
    agent_group.add_argument(
        "--mcp-js",
        action="store_true",
        help="Use mcp-js (JavaScript/V8) environment instead of shell. "
             "The agent will use filesystem APIs to read/edit code.",
    )
    agent_group.add_argument(
        "--mcp-js-binary",
        default=None,
        help="Path to the mcp-js (mcp-v8) binary. Required when --mcp-js is used. "
             "Build from https://github.com/r33drichards/mcp-js with: "
             "cd server && cargo build --release",
    )

    # Dataset options
    data_group = parser.add_argument_group("Dataset options")
    data_group.add_argument(
        "--subset",
        default="lite",
        choices=["full", "verified", "lite", "multimodal", "multilingual"],
        help="SWE-bench subset (default: lite)",
    )
    data_group.add_argument(
        "--split",
        default="test",
        help="Dataset split (default: test)",
    )
    data_group.add_argument(
        "--slice",
        default="",
        help="Slice spec, e.g. '0:5' for first 5 instances",
    )
    data_group.add_argument(
        "--filter",
        default="",
        dest="filter_spec",
        help="Regex filter for instance IDs",
    )
    data_group.add_argument(
        "--instance-ids",
        nargs="+",
        default=None,
        help="Specific instance IDs to run on",
    )

    # Evaluation options
    eval_group = parser.add_argument_group("Evaluation options")
    eval_group.add_argument(
        "--run-id",
        default=None,
        help="Run ID for evaluation (default: auto-generated)",
    )
    eval_group.add_argument(
        "--output-dir", "-o",
        default=None,
        help="Output directory for agent results (default: ./mini_swe_agent_results/<run_id>)",
    )
    eval_group.add_argument(
        "--eval-workers",
        type=int,
        default=4,
        help="Number of parallel workers for SWE-bench evaluation (default: 4)",
    )
    eval_group.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Timeout per instance in seconds for evaluation (default: 1800)",
    )
    eval_group.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip SWE-bench evaluation (only run agent)",
    )

    # Shortcut: evaluate existing predictions
    parser.add_argument(
        "--predictions-only",
        default=None,
        help="Skip agent run; evaluate an existing predictions file (preds.json or .jsonl)",
    )

    # Pass-through args for mini-swe-agent
    parser.add_argument(
        "extra_args",
        nargs="*",
        help="Extra arguments passed through to mini-swe-agent",
    )

    args = parser.parse_args()

    # Handle --mcp-js configuration
    if args.mcp_js:
        if args.mcp_js_binary:
            os.environ["MCP_JS_BINARY"] = args.mcp_js_binary
        elif not os.environ.get("MCP_JS_BINARY"):
            # Try common locations
            for candidate in [
                "server",  # if on PATH
                "/usr/local/bin/mcp-v8",
                str(Path.home() / "mcp-js" / "server" / "target" / "release" / "server"),
            ]:
                if Path(candidate).exists() or subprocess.run(
                    ["which", candidate], capture_output=True
                ).returncode == 0:
                    os.environ["MCP_JS_BINARY"] = candidate
                    break
            else:
                print("WARNING: mcp-js binary not found. Set --mcp-js-binary or MCP_JS_BINARY env var.")
                print("Build from: cd mcp-js/server && cargo build --release")

        # Auto-select the mcp-js config if none specified
        if not args.config:
            args.config = "swebench_mcp_js.yaml"
            print(f"Using mcp-js config: {args.config}")

    # Generate run ID
    if args.run_id is None:
        import time
        suffix = "_mcpjs" if args.mcp_js else ""
        args.run_id = f"mini_swe_agent{suffix}_{int(time.time())}"

    output_dir = Path(args.output_dir) if args.output_dir else Path("mini_swe_agent_results") / args.run_id

    # Determine dataset name for evaluation
    dataset_mapping = {
        "full": "princeton-nlp/SWE-bench",
        "verified": "princeton-nlp/SWE-bench_Verified",
        "lite": "princeton-nlp/SWE-bench_Lite",
        "multimodal": "princeton-nlp/SWE-bench_Multimodal",
        "multilingual": "swe-bench/SWE-bench_Multilingual",
    }
    dataset_name = dataset_mapping[args.subset]

    if args.predictions_only:
        # Skip agent run, just evaluate
        preds_path = Path(args.predictions_only)
        if not preds_path.exists():
            print(f"ERROR: predictions file not found: {preds_path}")
            sys.exit(1)

        # Convert if needed
        if preds_path.suffix == ".json":
            jsonl_path = preds_path.with_suffix(".jsonl")
            convert_preds_for_swebench(preds_path, jsonl_path)
            eval_preds_path = jsonl_path
        else:
            eval_preds_path = preds_path

    else:
        # Step 1: Install mini-swe-agent fork
        if not args.skip_install:
            install_dir = Path(args.install_dir) if args.install_dir else Path("/tmp/mini-swe-agent-fork")
            print(f"\n{'='*60}")
            print("STEP 1: Installing mini-swe-agent fork")
            print(f"{'='*60}")
            install_mini_swe_agent(args.fork_url, args.fork_branch, install_dir)
        else:
            print("\nSkipping mini-swe-agent installation (--skip-install)")

        # Step 2: Run mini-swe-agent
        print(f"\n{'='*60}")
        print("STEP 2: Running mini-swe-agent on SWE-bench")
        print(f"{'='*60}")
        preds_path = run_mini_swe_agent(
            output_dir=output_dir,
            subset=args.subset,
            split=args.split,
            slice_spec=args.slice,
            filter_spec=args.filter_spec,
            instance_ids=args.instance_ids,
            model=args.model,
            workers=args.workers,
            config_path=args.config,
            extra_args=args.extra_args if args.extra_args else None,
        )

        # Step 3: Convert predictions
        print(f"\n{'='*60}")
        print("STEP 3: Converting predictions for SWE-bench")
        print(f"{'='*60}")
        jsonl_path = output_dir / "preds.jsonl"
        convert_preds_for_swebench(preds_path, jsonl_path)
        eval_preds_path = jsonl_path

    # Step 4: Run SWE-bench evaluation
    if not args.skip_eval:
        print(f"\n{'='*60}")
        print("STEP 4: Running SWE-bench evaluation")
        print(f"{'='*60}")
        run_swebench_evaluation(
            predictions_path=eval_preds_path,
            run_id=args.run_id,
            dataset_name=dataset_name,
            split=args.split,
            instance_ids=args.instance_ids,
            max_workers=args.eval_workers,
            timeout=args.timeout,
        )

        # Print summary
        if preds_path.exists() if not args.predictions_only else eval_preds_path.exists():
            summary_path = preds_path if not args.predictions_only else eval_preds_path.with_suffix(".json")
            if summary_path.exists():
                print_summary(summary_path, args.run_id)
    else:
        print("\nSkipping SWE-bench evaluation (--skip-eval)")
        print(f"Predictions saved to: {preds_path}")
        print(f"To evaluate later, run:")
        print(f"  python test_mini_swe_agent.py --predictions-only {preds_path} --run-id {args.run_id}")


if __name__ == "__main__":
    main()
