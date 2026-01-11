# server.py

from mcp.server.fastmcp import FastMCP
from crew import run_assignment_analysis

mcp = FastMCP("student-assignment-analyzer")

@mcp.tool()
def analyze_assignment() -> str:
    """
    Summarize sample_assignment.txt
    """
    return run_assignment_analysis()

if __name__ == "__main__":
    mcp.run(transport="stdio")
