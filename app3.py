import asyncio
import logging
import operator
import platform
from datetime import datetime
from pathlib import Path
from typing import Annotated, List, Literal, Sequence, TypedDict

from dotenv import load_dotenv

load_dotenv()

logging.getLogger("langchain_google_genai._function_utils").setLevel(logging.ERROR)

from IPython.display import Image, display
from langchain_core.messages import (BaseMessage, HumanMessage, SystemMessage,
                                     ToolMessage, filter_messages)
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

config = {
    "configurable": {"thread_id": "research_003"},
    "run_name": "MCP Research Agent",
    "tags": ["module3", "mcp", "langgraph", "assignment"],
}

# ===== CONFIGURATION =====

model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
compress_model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0, max_tokens=8000)


def get_today_str() -> str:
    return datetime.now().strftime("%a %b %d, %Y")


def get_current_dir() -> Path:
    """Current directory of this module (works in scripts and notebooks)."""
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


# MCP server configuration - official filesystem server for local document access
FILES_DIR = str(get_current_dir() / "files")

mcp_config = {
    "filesystem": {
        
        "command": "cmd" if platform.system() == "Windows" else "npx",
        "args": (
            ["/c", "npx", "-y", "@modelcontextprotocol/server-filesystem", FILES_DIR]
            if platform.system() == "Windows"
            else ["-y", "@modelcontextprotocol/server-filesystem", FILES_DIR]
        ),
        "transport": "stdio",  # Communication via stdin/stdout
    }
}

_client = None


def get_mcp_client():
    """Get or initialize the MCP client lazily."""
    global _client
    if _client is None:
        _client = MultiServerMCPClient(mcp_config)
    return _client


# ===== STATE DEFINITIONS =====

class ResearcherState(TypedDict):
    researcher_messages: Annotated[Sequence[BaseMessage], add_messages]
    tool_call_iterations: int
    research_topic: str
    compressed_research: str
    raw_notes: Annotated[List[str], operator.add]


class ResearcherOutputState(TypedDict):
    compressed_research: str
    raw_notes: Annotated[List[str], operator.add]
    researcher_messages: Annotated[Sequence[BaseMessage], add_messages]


# ===== PROMPTS =====

research_agent_prompt_with_mcp = """You are a research assistant conducting research on the user's input topic
using LOCAL FILES ONLY. Today's date is {date}.

You have access to filesystem tools from an MCP server (list_directory, read_file,
search_files, ...) plus a think_tool for reflection. Every filesystem tool call REQUIRES
a "path" argument - never call a filesystem tool with empty arguments.

The research documents live in this exact directory: {files_dir}

Instructions:
1. Use list_directory with path="{files_dir}" to see the available research documents.
2. Use read_file with the full file path (combine "{files_dir}" with the file name) to read documents relevant to the topic.
3. After reading files, use think_tool to reflect: what did I learn, is it enough?
4. Base your answer ONLY on the file contents - do not use outside knowledge.
5. HARD LIMIT: 6 tool calls maximum. When you have enough, answer WITHOUT calling tools."""

compress_research_system_prompt = """You are cleaning up research findings gathered from local documents.
Today's date is {date}.

Synthesize ALL the information from the tool results into a clean, comprehensive
summary. Preserve every relevant fact and mention which document each fact came from.
Do NOT add information that is not in the findings."""

compress_research_human_message = """Compress the research findings above into a well-organized summary
that fully answers the research topic."""


# ===== TOOLS =====

@tool(parse_docstring=True)
def think_tool(reflection: str) -> str:
    """Tool for strategic reflection on research progress and decision-making.

    Use after reading files to analyze results and plan next steps: what did I find,
    what is missing, do I have enough to answer, should I read more or stop?

    Args:
        reflection: Your detailed reflection on progress, findings, gaps, and next steps

    Returns:
        Confirmation that the reflection was recorded
    """
    return f"Reflection recorded: {reflection}"


# ===== AGENT NODES =====

async def llm_call(state: ResearcherState):
    """Get the tools from the MCP server, bind them, and decide the next action."""
    client = get_mcp_client()
    mcp_tools = await client.get_tools()
    tools = mcp_tools + [think_tool]
    model_with_tools = model.bind_tools(tools)

    messages = (
        [SystemMessage(content=research_agent_prompt_with_mcp.format(date=get_today_str(), files_dir=FILES_DIR))]
        + list(state["researcher_messages"])
    )
    try:
        response = model_with_tools.invoke(messages)
    except groq.BadRequestError:
        # Groq rejected a tool call that was missing required arguments (e.g. "path").
        # Nudge the model with an explicit reminder and retry once.
        nudge = HumanMessage(
            content=f"Reminder: every filesystem tool call requires a 'path' argument. "
                    f"The documents are at \"{FILES_DIR}\". Please retry with the required argument included."
        )
        response = model_with_tools.invoke(messages + [nudge])

    return {"researcher_messages": [response]}


async def tool_node(state: ResearcherState):
    """Execute tool calls: MCP tools are async, think_tool is sync."""
    tool_calls = state["researcher_messages"][-1].tool_calls

    client = get_mcp_client()
    mcp_tools = await client.get_tools()
    tools_by_name = {t.name: t for t in mcp_tools + [think_tool]}

    observations = []
    for tool_call in tool_calls:
        selected = tools_by_name[tool_call["name"]]
        if tool_call["name"] == "think_tool":
            observations.append(selected.invoke(tool_call["args"]))       # sync
        else:
            observations.append(await selected.ainvoke(tool_call["args"]))  # async (MCP)

    tool_outputs = [
        ToolMessage(content=str(obs)[:8000], name=tc["name"], tool_call_id=tc["id"])
        for obs, tc in zip(observations, tool_calls)
    ]
    return {"researcher_messages": tool_outputs}


def compress_research(state: ResearcherState) -> dict:
    """Compress the findings into a summary suitable for further processing."""
    messages = ([SystemMessage(content=compress_research_system_prompt.format(date=get_today_str()))]
                + list(state.get("researcher_messages", []))
                + [HumanMessage(content=compress_research_human_message)])
    response = compress_model.invoke(messages)
    raw_notes = [str(m.content) for m in filter_messages(
        list(state["researcher_messages"]), include_types=["tool", "ai"])]
    return {"compressed_research": str(response.content), "raw_notes": ["\n".join(raw_notes)]}


# ===== ROUTING LOGIC =====

def should_continue(state: ResearcherState) -> Literal["tool_node", "compress_research"]:
    """Continue the loop if tools were called, otherwise compress and finish."""
    return "tool_node" if state["researcher_messages"][-1].tool_calls else "compress_research"


# ===== GRAPH CONSTRUCTION =====

agent_builder_mcp = StateGraph(ResearcherState, output_schema=ResearcherOutputState)
agent_builder_mcp.add_node("llm_call", llm_call)
agent_builder_mcp.add_node("tool_node", tool_node)
agent_builder_mcp.add_node("compress_research", compress_research)
agent_builder_mcp.add_edge(START, "llm_call")
agent_builder_mcp.add_conditional_edges("llm_call", should_continue,
                                        {"tool_node": "tool_node", "compress_research": "compress_research"})
agent_builder_mcp.add_edge("tool_node", "llm_call")  # loop back for more processing
agent_builder_mcp.add_edge("compress_research", END)

agent_mcp = agent_builder_mcp.compile()

# Print the graph architecture (required in the submission)
print("=" * 60)
print("GRAPH ARCHITECTURE")
print("=" * 60)
print(agent_mcp.get_graph(xray=True).draw_ascii())
try:
    display(Image(agent_mcp.get_graph(xray=True).draw_mermaid_png()))
    with open("module3_research_agent_mcp_graph.png", "wb") as f:
        f.write(agent_mcp.get_graph(xray=True).draw_mermaid_png())
except Exception as e:
    print(f"[could not render PNG image: {e}]")


async def main() -> None:
    topic = input("\nAsk a question about the local documents: ")
    result = await agent_mcp.ainvoke(
        {"researcher_messages": [HumanMessage(content=topic)], "research_topic": topic},
        config=config,
    )
    print("\n### Compressed Research ###\n")
    print(result["compressed_research"])


if __name__ == "__main__":
    asyncio.run(main())