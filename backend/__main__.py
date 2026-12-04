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
    import asyncio

    from . import shutdown, state

    GRACE = 1.5  # s that the connections get to close by themselves after Ctrl+C

    def quiet_connection_errors(loop, context):
        # Windows: a browser that closes a connection abruptly makes asyncio print "ConnectionResetError: [WinError 10054]"
        # from the Proactor transport. It is harmless noise.
        if isinstance(context.get("exception"), (ConnectionResetError, ConnectionAbortedError)):
            return
        loop.default_exception_handler(context)

    class Server(uvicorn.Server):
        async def serve(self, sockets=None):
            asyncio.get_running_loop().set_exception_handler(quiet_connection_errors)
            await super().serve(sockets)

        def handle_exit(self, sig, frame):
            """Ctrl+C: the streams end by themselves (shutdown.event). What still hangs on after GRACE seconds
            (e.g. a half-open connection of the browser) is dropped - silently, not with a wall of errors."""
            if not shutdown.event.is_set():
                shutdown.event.set()
                timer = threading.Timer(GRACE, lambda: setattr(self, "force_exit", True))
                timer.daemon = True
                timer.start()
            super().handle_exit(sig, frame)

    config = uvicorn.Config("backend.app:app", host=args.host, port=args.port, log_level="warning",
                            timeout_graceful_shutdown=5)  # only a safety net, force_exit comes earlier
    try:
        Server(config).run()
    except KeyboardInterrupt:  # uvicorn re-raises Ctrl+C after the shutdown (uvicorn.run() swallows it, Server.run() doesn't)
        pass
    finally:
        # Normally the lifespan stops the workers; with force_exit uvicorn skips the lifespan -> do it here (idempotent),
        # otherwise worker processes (they ignore Ctrl+C) would stay behind.
        if state.jobs is not None:
            state.jobs.shutdown()


if __name__ == "__main__":
    main()
