"""Agent middleware, passed to create_agent(middleware=MIDDLEWARE) in agent.py.

Error handling has three layers (see tool_middleware/error_report.py for the message format):
  1. tool        tool_bag/_*.py returns expected errors itself  -> "[layer=tool ...]"
  2. middleware  this file catches anything a tool did not expect -> "[layer=middleware ...]"
  3. agent.py    main() catches errors outside tools (API key, network) and prints [error]
"""

from langchain.agents.middleware import ToolErrorMiddleware

from .error_report import report


def _unexpected_tool_error(exc, request):
    """A tool raised instead of returning an 'Error: ...' text. Send it to the model as a
    tool error (so the agent keeps going) and say where it was raised."""
    return report(exc, tool=request.tool_call["name"], layer="middleware")


MIDDLEWARE = [ToolErrorMiddleware(_unexpected_tool_error)]
