"""Flag "the server is shutting down" - set by backend/__main__.py on Ctrl+C.

Streams (SSE) check it and end by themselves. Otherwise uvicorn would have to wait for the browser to close them,
or cancel them by force after the timeout (which prints a wall of errors).
"""
import threading

event = threading.Event()
