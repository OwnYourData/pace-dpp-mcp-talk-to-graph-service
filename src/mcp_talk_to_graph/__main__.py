"""Run: python -m mcp_talk_to_graph"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

if not __package__:  # started as a plain script (e.g. IDE debugger): make the package importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logger = logging.getLogger(__name__)


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    from mcp_talk_to_graph.api import create_app
    from mcp_talk_to_graph.config import Settings

    settings = Settings.from_env()
    logger.info(
        "Starting mcp-talk-to-graph-service on port %d (mcp_url=%s, max_steps=%d, context_turns=%d)",
        settings.port, settings.mcp_url, settings.max_steps, settings.context_turns,
    )
    uvicorn.run(create_app(settings), host="0.0.0.0", port=settings.port)


if __name__ == "__main__":
    main()
