"""Command line entry point.

    python src/main.py train                    # compare models, train the chosen one, write docs/results.md
    python src/main.py route "what colour is the car at 2:15?"
    python src/main.py serve --port 8000        # HTTP API: POST /route
"""
import argparse
import json


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Video query router: whole video, clip, or frame?")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="compare models on Video-MME, save the chosen one, write docs/results.md")
    t.add_argument("--no-encoder", action="store_true", help="skip the slow sentence-encoder comparison")
    r = sub.add_parser("route", help="route one or more queries")
    r.add_argument("queries", nargs="+")
    s = sub.add_parser("serve", help="start the HTTP API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    if a.cmd == "train":
        from intent_router.evaluate import run

        run(with_encoder=not a.no_encoder)
    elif a.cmd == "route":
        from intent_router.router import Router

        for plan in Router().route(a.queries):
            print(json.dumps(plan))
    else:
        import uvicorn

        from intent_router.serve import app

        uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
