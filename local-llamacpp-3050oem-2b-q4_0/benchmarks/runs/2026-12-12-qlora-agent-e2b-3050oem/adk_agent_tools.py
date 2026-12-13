"""Tools of the ADK agent, shared by adk_agent.py and capture_tools.py."""
import ws
from google.adk.tools import ToolContext
SYSTEM = ws.SYSTEM
CUR = {"files": None, "answer": None}


def list_files(dir: str) -> str:
    """List the files in a directory of the workspace.

    Args:
        dir: Directory, e.g. '.' or 'configs'
    """
    return ws.run_tool(CUR["files"], "list_files", {"dir": dir})


def read_file(path: str, start_line: int = 1) -> str:
    """Read up to 60 lines of a file, starting at start_line (1-based).

    Args:
        path: Path of the file.
        start_line: First line to read, default 1
    """
    return ws.run_tool(CUR["files"], "read_file", {"path": path, "start_line": start_line})


def search(text: str) -> str:
    """Find lines containing the text in any file. Returns up to 15 matches as path:line: text.

    Args:
        text: Text to find.
    """
    return ws.run_tool(CUR["files"], "search", {"text": text})


def submit_answer(answer: str, tool_context: ToolContext) -> str:
    """Submit the final answer to the current question.

    Args:
        answer: The answer.
    """
    if CUR["answer"] is None:
        CUR["answer"] = str(answer)
    tool_context.actions.skip_summarization = True
    return "Answer recorded."


TOOLS = [list_files, read_file, search, submit_answer]
