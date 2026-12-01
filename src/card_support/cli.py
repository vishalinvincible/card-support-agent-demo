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

    sub.add_parser("train", help="Download Banking77 and retrain the committed model")
    sub.add_parser("eval", help="Print the committed Banking77 scorecard")

    args = parser.parse_args(argv)
    if args.command == "serve":
        import uvicorn

        uvicorn.run("card_support.server:app", host=args.host, port=args.port, reload=False)
        return
    if args.command == "train":
        from card_support.train import train_default

        train_default()
        return
    if args.command == "eval":
        summary_path = artifact_dir() / "eval_summary.json"
        if not summary_path.exists():
            raise SystemExit("No scorecard yet. Run: uv run card-support train")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
