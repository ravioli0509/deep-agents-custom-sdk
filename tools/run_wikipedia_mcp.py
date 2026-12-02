"""Run the community Wikipedia MCP server under its own User-Agent.

The ``wikipedia-mcp`` package sends every request as
``WikipediaMCPServer/<version> (https://github.com/rudra-ravi/wikipedia-mcp)``.
Every user of the package shares that string, and Wikimedia throttles shared
agents: each request gets HTTP 429 with ``Retry-After: 30`` or more, and the
library then sleeps that long. The package has no option for it, so this wrapper
swaps the User-Agent before starting the server, which takes the same arguments.

    uvx --from wikipedia-mcp python tools/run_wikipedia_mcp.py --transport streamable-http \
        --host 127.0.0.1 --port 8200

Set ``WIKIPEDIA_USER_AGENT`` to identify yourself, as Wikimedia's policy asks:
https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy
"""

from __future__ import annotations

import os

from wikipedia_mcp import wikipedia_client
from wikipedia_mcp.__main__ import main

USER_AGENT = os.environ.get(
    "WIKIPEDIA_USER_AGENT",
    "deep-agents-sdk-demo/0.1 (https://github.com/ravioli0509/deep-agents-custom-sdk)",
)

_headers = wikipedia_client.WikipediaClient._get_request_headers
_wikipedia = wikipedia_client.wikipediaapi.Wikipedia


def _request_headers(self: wikipedia_client.WikipediaClient) -> dict[str, str]:
    return {**_headers(self), "User-Agent": USER_AGENT}


def _wikipedia_with_agent(*args: object, **kwargs: object) -> object:
    return _wikipedia(*args, **{**kwargs, "user_agent": USER_AGENT})


wikipedia_client.WikipediaClient._get_request_headers = _request_headers  # type: ignore[method-assign]
wikipedia_client.wikipediaapi.Wikipedia = _wikipedia_with_agent  # type: ignore[misc,assignment]

if __name__ == "__main__":
    main()
