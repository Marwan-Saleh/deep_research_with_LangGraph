import asyncio
import operator
from datetime import datetime
from typing import Annotated, List, Sequence

from dotenv import load_dotenv

load_dotenv()

from IPython.display import Image, display
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages

from app1 import clarify_with_user, write_research_brief
from app4 import supervisor_agent


def get_today_str() -> str:
    return datetime.now().strftime("%a %b %d, %Y")


# ===== STATE =====

class AgentInputState(MessagesState):
    """Input state for the full agent - only messages from user input."""
    pass


class AgentState(MessagesState):
    """Full state for the multi-agent research system."""
    research_brief: str
    supervisor_messages: Annotated[Sequence[BaseMessage], add_messages]
    raw_notes: Annotated[List[str], operator.add]
    notes: Annotated[List[str], operator.add]
    final_report: str


# ===== CONFIG =====

writer_model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0, max_tokens=8000)

final_report_generation_prompt = """Based on all the research conducted, create a comprehensive,
well-structured answer to the overall research brief:

<Research Brief>
{research_brief}
</Research Brief>

Today's date is {date}.

Here are the findings from the research that was conducted:

<Findings>
{findings}
</Findings>

Please create a detailed report that:
1. Is well-organized with proper Markdown headings (# title, ## sections)
2. Answers ALL aspects of the research brief
3. Includes specific facts and insights from the findings ONLY
4. References sources where available
5. Ends with a short conclusion"""


# ===== FINAL REPORT GENERATION =====

async def final_report_generation(state: AgentState):
    """Synthesize all research findings into a comprehensive final report."""
    notes = state.get("notes", [])
    findings = "\n".join(notes)

    final_report_prompt = final_report_generation_prompt.format(
        research_brief=state.get("research_brief", ""),
        findings=findings,
        date=get_today_str(),
    )
    final_report = await writer_model.ainvoke([HumanMessage(content=final_report_prompt)])
    report_text = final_report.text

    return {
        "final_report": report_text,
        "messages": ["Here is the final report: " + report_text],
    }

def prepare_supervisor_state(state: AgentState):
    return {
        "supervisor_messages": [
            HumanMessage(content=state["research_brief"])
        ]
    }
# ===== GRAPH CONSTRUCTION =====

deep_researcher_builder = StateGraph(AgentState, input_schema=AgentInputState)

deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)
deep_researcher_builder.add_node("write_research_brief", write_research_brief)
deep_researcher_builder.add_node("prepare_supervisor_state", prepare_supervisor_state)
deep_researcher_builder.add_node("supervisor_subgraph", supervisor_agent)
deep_researcher_builder.add_node("final_report_generation", final_report_generation)

deep_researcher_builder.add_edge(START, "clarify_with_user")
deep_researcher_builder.add_edge("write_research_brief", "prepare_supervisor_state")
deep_researcher_builder.add_edge("prepare_supervisor_state", "supervisor_subgraph")
deep_researcher_builder.add_edge("supervisor_subgraph", "final_report_generation")
deep_researcher_builder.add_edge("final_report_generation", END)

# LangGraph API/Studio manages persistence itself, so this graph must be
# compiled without a custom checkpointer.
full_agent = deep_researcher_builder.compile()

# For direct CLI runs (`python app5.py`), compile a second copy with a
# checkpointer so multi-turn clarification works on one thread.
full_agent_cli = deep_researcher_builder.compile(checkpointer=InMemorySaver())

# Print the graph architecture (required in the submission)
print("=" * 60)
print("GRAPH ARCHITECTURE")
print("=" * 60)
print(full_agent.get_graph(xray=True).draw_ascii())
try:
    display(Image(full_agent.get_graph(xray=True).draw_mermaid_png()))
    with open("module5_full_agent_graph.png", "wb") as f:
        f.write(full_agent.get_graph(xray=True).draw_mermaid_png())
except Exception as e:
    print(f"[could not render PNG image: {e}]")


async def main() -> None:
    thread = {"configurable": {"thread_id": "1", "recursion_limit": 50}}

    request = input("\nEnter your research request: ")
    result = await full_agent_cli.ainvoke(
        {"messages": [HumanMessage(content=request)]}, config=thread)
    print(f"\n[ai] {result['messages'][-1].content[:500]}\n")

    # If the agent asked a clarifying question, answer it (same thread)
    while not result.get("final_report"):
        answer = input("Your answer: ")
        result = await full_agent_cli.ainvoke(
            {"messages": [HumanMessage(content=answer)]}, config=thread)
        print(f"\n[ai] {result['messages'][-1].content[:500]}\n")

    print("\n### Final Report ###\n")
    print(result["final_report"])

    with open("final_report.md", "w", encoding="utf-8") as f:
        f.write(result["final_report"])
    print("\n[final report saved to final_report.md]")


if __name__ == "__main__":
    asyncio.run(main())