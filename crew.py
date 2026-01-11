# crew.py

import os
import sys
import json
import logging
import litellm

from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import FileReadTool

# Silence logs safely (does NOT break MCP)
os.environ["LITELLM_LOG"] = "ERROR"
os.environ["CREWAI_LOG_LEVEL"] = "ERROR"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

litellm.set_verbose = False
litellm.suppress_debug_info = True
litellm.turn_off_message_logging = True

logging.getLogger().setLevel(logging.CRITICAL)

def run_assignment_analysis():
    # --- IMPORTANT: suppress stdout ONLY inside tool execution ---
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    try:
        sys.stdout = open(os.devnull, "w")
        sys.stderr = open(os.devnull, "w")

        llm = LLM(
            model="ollama/llama3.1:8b",
            base_url="http://localhost:11434",
            timeout=30
        )

        file_reader = FileReadTool()

        reader = Agent(
            role="Assignment Reader",
            goal="Read the assignment file exactly",
            backstory="You read academic text precisely.",
            tools=[file_reader],
            llm=llm,
            verbose=False
        )

        summarizer = Agent(
            role="Assignment Summarizer",
            goal="Summarize the assignment in simple words",
            backstory="You explain like a teacher.",
            llm=llm,
            verbose=False
        )

        read_task = Task(
            description=(
                "Use FileReadTool to read the file "
                "'assignments/sample_assignment.txt' and return its full content."
            ),
            expected_output="Exact assignment content",
            agent=reader
        )

        summary_task = Task(
            description="Summarize the assignment content simply.",
            expected_output="Simple summary",
            agent=summarizer
        )

        crew = Crew(
            agents=[reader, summarizer],
            tasks=[read_task, summary_task],
            process=Process.sequential,
            max_execution_time=25
        )

        result = crew.kickoff()

        return json.dumps({
            "summary": str(result.raw).strip()
        })

    except Exception as e:
        return json.dumps({"error": str(e)})

    finally:
        # Restore stdout/stderr so MCP can respond correctly
        sys.stdout = original_stdout
        sys.stderr = original_stderr
