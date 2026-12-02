"""Command line: train the model, print the scorecard, or serve the desk."""

from __future__ import annotations

import argparse
import json

from card_support.paths import artifact_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="card-support", description="Card desk demo")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Start the local desk at http://127.0.0.1:8000")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    train = sub.add_parser("train", help="Download a public dataset and retrain its committed model")
    train.add_argument(
        "--dataset",
        choices=("banking77", "bitext", "all"),
        default="all",
        help="banking77, bitext (26,872 rows), or all",
    )
    evaluate = sub.add_parser("eval", help="Print a committed scorecard")
    evaluate.add_argument(
        "--dataset",
        choices=("banking77", "bitext", "all"),
        default="all",
        help="banking77, bitext, or all",
    )

    args = parser.parse_args(argv)
    if args.command == "serve":
        import uvicorn

        uvicorn.run("card_support.server:app", host=args.host, port=args.port, reload=False)
        return
    if args.command == "train":
        from card_support.train import train_selected

        train_selected(args.dataset)
        return
    if args.command == "eval":
        names = ["banking77", "bitext"] if args.dataset == "all" else [args.dataset]
        files = {
            "banking77": artifact_dir() / "eval_summary.json",
            "bitext": artifact_dir() / "bitext_eval_summary.json",
        }
        missing = [name for name in names if not files[name].exists()]
        if missing:
            raise SystemExit(f"No scorecard for {', '.join(missing)}. Run: uv run card-support train --dataset all")
        payload = {
            name: json.loads(files[name].read_text(encoding="utf-8"))
            for name in names
        }
        print(json.dumps(payload if len(payload) > 1 else next(iter(payload.values())), indent=2))


if __name__ == "__main__":
    main()
