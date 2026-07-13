import asyncio
import operator
from datetime import datetime
from typing import Annotated, List, Literal, Sequence, TypedDict

from dotenv import load_dotenv

load_dotenv()

from IPython.display import Image, display
from langchain_core.messages import (BaseMessage, HumanMessage, SystemMessage,
                                     ToolMessage, filter_messages)
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel, Field

from app2 import researcher_agent, think_tool

try:
    import nest_asyncio
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            nest_asyncio.apply()
    except ImportError:
        pass
except ImportError:
    pass

config = {
    "configurable": {"thread_id": "research_004"},
    "run_name": "Research Supervisor",
    "tags": ["module4", "supervisor", "multi-agent", "langgraph", "assignment"],
}


def get_today_str() -> str:
    return datetime.now().strftime("%a %b %d, %Y")


# ===== STATE AND TOOLS =====

class SupervisorState(TypedDict):
    """State for the multi-agent research supervisor."""
    # Messages exchanged with supervisor for coordination and decision-making
    supervisor_messages: Annotated[Sequence[BaseMessage], add_messages]
    # Detailed research brief that guides the overall research direction
    research_brief: str
    # Processed and structured notes ready for final report generation
    notes: Annotated[List[str], operator.add]
    # Counter tracking the number of research iterations performed
    research_iterations: int
    # Raw unprocessed research notes collected from sub-agent research
    raw_notes: Annotated[List[str], operator.add]


@tool
class ConductResearch(BaseModel):
    """Tool for delegating a research task to a specialized sub-agent."""
    research_topic: str = Field(
        description="The topic to research. Should be a single topic, and should be described in high detail (at least a paragraph).",
    )


@tool
class ResearchComplete(BaseModel):
    """Tool for indicating that the research process is complete."""
    pass


def get_notes_from_tool_calls(messages: Sequence[BaseMessage]) -> List[str]:
    """Extract the sub-agents' compressed findings from ToolMessage objects.

    Each ConductResearch delegation returns the sub-agent's compressed research
    as the content of a ToolMessage; this collects them for the final report.
    """
    return [str(m.content) for m in filter_messages(list(messages), include_types="tool")]


# ===== PROMPT =====

lead_researcher_prompt = """You are a research supervisor. Your job is to conduct research by calling
the "ConductResearch" tool. Today's date is {date}.

Tools:
1. ConductResearch: delegate a research task to a specialized sub-agent
2. ResearchComplete: indicate that research is complete
3. think_tool: reflect and plan during research

CRITICAL: use think_tool BEFORE calling ConductResearch to plan your approach,
and AFTER each ConductResearch to assess progress.

Instructions:
- Break the research brief into clear, independent research topics.
- For a simple fact-finding question, call ConductResearch ONCE with the topic.
- For comparisons or multi-part questions, you can make MULTIPLE ConductResearch
  calls in a SINGLE response to run them in parallel.
  Maximum {max_concurrent_research_units} parallel calls per response.
- Each ConductResearch call spawns a dedicated sub-agent: give complete standalone
  instructions - sub-agents cannot see other agents' work.
- HARD LIMIT: stop after {max_researcher_iterations} total tool-calling rounds.
- When the findings answer the brief comprehensively, call ResearchComplete."""


# ===== CONFIGURATION =====

supervisor_tools_list = [ConductResearch, ResearchComplete, think_tool]
supervisor_model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
supervisor_model_with_tools = supervisor_model.bind_tools(supervisor_tools_list)

max_researcher_iterations = 6   
max_concurrent_researchers = 3  

# ===== SUPERVISOR NODES =====

async def supervisor(state: SupervisorState) -> Command[Literal["supervisor_tools"]]:
    """Coordinate research: decide what to delegate, reflect, or finish."""
    supervisor_messages = state.get("supervisor_messages", [])
    system_message = lead_researcher_prompt.format(
        date=get_today_str(),
        max_concurrent_research_units=max_concurrent_researchers,
        max_researcher_iterations=max_researcher_iterations,
    )
    response = await supervisor_model_with_tools.ainvoke(
        [SystemMessage(content=system_message)] + list(supervisor_messages)
    )
    print(f"[supervisor] tool calls: {[tc['name'] for tc in response.tool_calls] or 'none'}")

    return Command(
        goto="supervisor_tools",
        update={
            "supervisor_messages": [response],
            "research_iterations": state.get("research_iterations", 0) + 1,
        },
    )


async def supervisor_tools(state: SupervisorState) -> Command[Literal["supervisor", "__end__"]]:
    """Execute the supervisor's decisions: reflect, launch parallel research, or end."""
    supervisor_messages = state.get("supervisor_messages", [])
    research_iterations = state.get("research_iterations", 0)
    most_recent_message = supervisor_messages[-1]

    tool_messages = []
    all_raw_notes = []
    next_step = "supervisor"
    should_end = False

    # Check exit criteria first
    exceeded_iterations = research_iterations >= max_researcher_iterations
    no_tool_calls = not most_recent_message.tool_calls
    research_complete = any(tc["name"] == "ResearchComplete"
                            for tc in most_recent_message.tool_calls)

    if exceeded_iterations or no_tool_calls or research_complete:
        should_end = True
        next_step = END
    else:
        try:
            think_tool_calls = [tc for tc in most_recent_message.tool_calls
                                if tc["name"] == "think_tool"]
            conduct_research_calls = [tc for tc in most_recent_message.tool_calls
                                      if tc["name"] == "ConductResearch"]

            # Handle think_tool calls (synchronous)
            for tc in think_tool_calls:
                observation = think_tool.invoke(tc["args"])
                tool_messages.append(ToolMessage(
                    content=observation, name=tc["name"], tool_call_id=tc["id"]))

            # Handle ConductResearch calls (asynchronous, in PARALLEL)
            if conduct_research_calls:
                print(f"[delegating {len(conduct_research_calls)} research task(s) in parallel]")
                coros = [
                    researcher_agent.ainvoke({
                        "researcher_messages": [HumanMessage(content=tc["args"]["research_topic"])],
                        "research_topic": tc["args"]["research_topic"],
                    })
                    for tc in conduct_research_calls
                ]
                tool_results = await asyncio.gather(*coros)

                tool_messages.extend([
                    ToolMessage(
                        content=result.get("compressed_research", "Error synthesizing research report"),
                        name=tc["name"], tool_call_id=tc["id"])
                    for result, tc in zip(tool_results, conduct_research_calls)
                ])
                all_raw_notes = ["\n".join(result.get("raw_notes", []))
                                 for result in tool_results]

        except Exception as e:
            print(f"Error in supervisor tools: {e}")
            should_end = True
            next_step = END

    # Single return point
    if should_end:
        return Command(
            goto=next_step,
            update={
                "notes": get_notes_from_tool_calls(supervisor_messages),
                "research_brief": state.get("research_brief", ""),
            },
        )
    return Command(
        goto=next_step,
        update={"supervisor_messages": tool_messages, "raw_notes": all_raw_notes},
    )


# ===== GRAPH CONSTRUCTION =====
# Routing is done by Command objects, so the only static edge is the entry point.

supervisor_builder = StateGraph(SupervisorState)
supervisor_builder.add_node("supervisor", supervisor)
supervisor_builder.add_node("supervisor_tools", supervisor_tools)
supervisor_builder.add_edge(START, "supervisor")
supervisor_agent = supervisor_builder.compile()

# Print the graph architecture (required in the submission)
print("=" * 60)
print("GRAPH ARCHITECTURE")
print("=" * 60)
print(supervisor_agent.get_graph(xray=True).draw_ascii())
try:
    display(Image(supervisor_agent.get_graph(xray=True).draw_mermaid_png()))
    with open("module4_supervisor_graph.png", "wb") as f:
        f.write(supervisor_agent.get_graph(xray=True).draw_mermaid_png())
except Exception as e:
    print(f"[could not render PNG image: {e}]")


async def main() -> None:
    brief = input("\nEnter your research brief: ")
    result = await supervisor_agent.ainvoke(
        {"supervisor_messages": [HumanMessage(content=brief)], "research_brief": brief},
        config=config,
    )
    print("\n### Collected Research Notes ###")
    for i, note in enumerate(result.get("notes", []), 1):
        print(f"\n--- Note {i} ---\n{note}")


if __name__ == "__main__":
    asyncio.run(main())