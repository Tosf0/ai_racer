"""Start the dashboard:

    .venv\\Scripts\\python.exe -m backend              ->  http://localhost:8050  (+ opens the browser)
    .venv\\Scripts\\python.exe -m backend --port 9000 --no-browser

The server only reads what training writes (models/) - it does not affect training in any way. Analyses and
races are computed in 2 worker processes with low priority.
"""
import argparse
import sys
import threading
import webbrowser


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this computer only")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    import uvicorn
    url = f"http://localhost:{args.port}"
    print(f"AI Racer dashboard: {url}   (API: {url}/docs, Ctrl+C = konec)")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run("backend.app:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
