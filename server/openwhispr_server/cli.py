"""Uvicorn CLI entrypoint for the OpenWhispr Mac Mini API server."""

from __future__ import annotations

import logging
import os

import uvicorn

from openwhispr_server.app import build_app_from_env


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("OPENWHISPR_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    host = os.environ.get("OPENWHISPR_HOST", "127.0.0.1")
    port = int(os.environ.get("OPENWHISPR_PORT", "8765"))
    app = build_app_from_env()
    uvicorn.run(app, host=host, port=port, access_log=False)


if __name__ == "__main__":
    main()
