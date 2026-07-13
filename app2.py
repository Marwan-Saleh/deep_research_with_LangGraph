import operator
from datetime import datetime
from typing import Annotated, List, Literal, Sequence, TypedDict

from dotenv import load_dotenv

load_dotenv()

from IPython.display import Image, display
from langchain_core.messages import (BaseMessage, HumanMessage, SystemMessage,
                                     ToolMessage, filter_messages)
from langchain_core.tools import InjectedToolArg, tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from tavily import TavilyClient

config = {
    "configurable": {"thread_id": "research_002"},
    "run_name": "Research Agent",
    "tags": ["module2", "research-agent", "langgraph", "assignment"],
}

# ===== CONFIGURATION =====

model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
summarization_model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
compress_model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0, max_tokens=8000)
tavily_client = TavilyClient()


def get_today_str() -> str:
    return datetime.now().strftime("%a %b %d, %Y")


# ===== STATE DEFINITIONS =====

class ResearcherState(TypedDict):
    """Full state: message history, iteration count, topic, and findings."""
    researcher_messages: Annotated[Sequence[BaseMessage], add_messages]
    tool_call_iterations: int
    research_topic: str
    compressed_research: str
    raw_notes: Annotated[List[str], operator.add]


class ResearcherOutputState(TypedDict):
    """Output schema: only what the caller (e.g. a supervisor) needs."""
    compressed_research: str
    raw_notes: Annotated[List[str], operator.add]
    researcher_messages: Annotated[Sequence[BaseMessage], add_messages]


class Summary(BaseModel):
    """Structured output schema for webpage summarization."""
    summary: str = Field(description="Concise summary of the webpage content")
    key_excerpts: str = Field(description="Important quotes and excerpts from the content")


# ===== PROMPTS =====

research_agent_prompt = f"""You are a research assistant conducting research on the user's input topic.
Today's date is {get_today_str()}.

Tools:
1. tavily_search: search the web for information about a query
2. think_tool: reflect on the research progress and plan next steps

Instructions:
- Start with broader searches, then narrow down as you learn more.
- After EACH tavily_search call, use think_tool to analyze the results:
  what did I find, what is missing, do I have enough to answer?
- HARD LIMIT: maximum 3 tavily_search calls. Simple topics need 1-2.
- When you can answer the question comprehensively, STOP calling tools and
  give your answer with the key findings."""

summarize_webpage_prompt = """Summarize this webpage content, focusing on information relevant for research.
Preserve important facts, numbers, and names. Today's date is {date}.

<webpage_content>
{webpage_content}
</webpage_content>"""

compress_research_system_prompt = """You are cleaning up research findings gathered by a researcher.
Today's date is {date}.

Synthesize ALL the information from the tool results and agent notes into a clean,
comprehensive report. Preserve every relevant fact, statistic, and source (with URLs
as inline citations). Do NOT add information that is not in the findings."""

compress_research_human_message = """Compress the research findings above into a well-organized summary
that fully answers the research topic."""


# ===== SEARCH UTILITIES =====

def tavily_search_multiple(search_queries: List[str], max_results: int = 3,
                           topic: str = "general", include_raw_content: bool = True) -> List[dict]:
    """Execute Tavily searches for multiple queries."""
    return [
        tavily_client.search(q, max_results=max_results,
                             include_raw_content=include_raw_content, topic=topic)
        for q in search_queries
    ]


def summarize_webpage_content(webpage_content: str) -> str:
    """Summarize raw webpage content with a structured-output model."""
    try:
        summary = summarization_model.with_structured_output(Summary).invoke([
            HumanMessage(content=summarize_webpage_prompt.format(
                webpage_content=webpage_content[:20000], date=get_today_str()))
        ])
        return (f"<summary>\n{summary.summary}\n</summary>\n\n"
                f"<key_excerpts>\n{summary.key_excerpts}\n</key_excerpts>")
    except Exception as e:
        print(f"Failed to summarize webpage: {e}")
        return webpage_content[:1000] + "..." if len(webpage_content) > 1000 else webpage_content


def deduplicate_search_results(search_results: List[dict]) -> dict:
    """Deduplicate results by URL to avoid processing the same page twice."""
    unique_results = {}
    for response in search_results:
        for result in response["results"]:
            if result["url"] not in unique_results:
                unique_results[result["url"]] = result
    return unique_results


def process_search_results(unique_results: dict) -> dict:
    """Summarize raw content where available, otherwise keep the snippet."""
    summarized = {}
    for url, result in unique_results.items():
        content = (summarize_webpage_content(result["raw_content"])
                   if result.get("raw_content") else result["content"])
        summarized[url] = {"title": result["title"], "content": content}
    return summarized


def format_search_output(summarized_results: dict) -> str:
    """Format the processed results into one string with clear source separation."""
    if not summarized_results:
        return "No valid search results found. Please try different search queries."
    output = "Search results: \n\n"
    for i, (url, result) in enumerate(summarized_results.items(), 1):
        output += (f"\n\n--- SOURCE {i}: {result['title']} ---\n"
                   f"URL: {url}\n\nSUMMARY:\n{result['content']}\n\n" + "-" * 80 + "\n")
    return output


# ===== RESEARCH TOOLS =====

@tool(parse_docstring=True)
def tavily_search(query: str,
                  max_results: Annotated[int, InjectedToolArg] = 3,
                  topic: Annotated[Literal["general", "news", "finance"], InjectedToolArg] = "general") -> str:
    """Fetch results from Tavily search API with content summarization.

    Args:
        query: A single search query to execute
        max_results: Maximum number of results to return
        topic: Topic to filter results by ('general', 'news', 'finance')

    Returns:
        Formatted string of search results with summaries
    """
    search_results = tavily_search_multiple([query], max_results=max_results,
                                            topic=topic, include_raw_content=True)
    unique_results = deduplicate_search_results(search_results)
    summarized_results = process_search_results(unique_results)
    return format_search_output(summarized_results)


@tool(parse_docstring=True)
def think_tool(reflection: str) -> str:
    """Tool for strategic reflection on research progress and decision-making.

    Use after each search to analyze results and plan next steps: what did I find,
    what is missing, do I have enough to answer, should I search again or stop?

    Args:
        reflection: Your detailed reflection on progress, findings, gaps, and next steps

    Returns:
        Confirmation that the reflection was recorded
    """
    return f"Reflection recorded: {reflection}"


tools = [tavily_search, think_tool]
tools_by_name = {t.name: t for t in tools}
model_with_tools = model.bind_tools(tools)


# ===== AGENT NODES =====

def llm_call(state: ResearcherState):
    """Analyze current state and decide: call tools or give the final answer."""
    return {"researcher_messages": [
        model_with_tools.invoke(
            [SystemMessage(content=research_agent_prompt)] + list(state["researcher_messages"])
        )
    ]}


def tool_node(state: ResearcherState):
    """Execute all tool calls from the previous LLM response."""
    tool_calls = state["researcher_messages"][-1].tool_calls
    observations = [tools_by_name[tc["name"]].invoke(tc["args"]) for tc in tool_calls]
    tool_outputs = [
        ToolMessage(content=obs, name=tc["name"], tool_call_id=tc["id"])
        for obs, tc in zip(observations, tool_calls)
    ]
    return {"researcher_messages": tool_outputs}


def compress_research(state: ResearcherState) -> dict:
    """Compress all findings into a summary suitable for a supervisor."""
    messages = ([SystemMessage(content=compress_research_system_prompt.format(date=get_today_str()))]
                + list(state.get("researcher_messages", []))
                + [HumanMessage(content=compress_research_human_message)])
    response = compress_model.invoke(messages)
    raw_notes = [str(m.content) for m in filter_messages(
        list(state["researcher_messages"]), include_types=["tool", "ai"])]
    return {"compressed_research": str(response.content), "raw_notes": ["\n".join(raw_notes)]}


# ===== ROUTING LOGIC =====

def should_continue(state: ResearcherState) -> Literal["tool_node", "compress_research"]:
    """Tool calls made -> continue the loop. Otherwise -> compress and finish."""
    return "tool_node" if state["researcher_messages"][-1].tool_calls else "compress_research"


# ===== GRAPH CONSTRUCTION =====

agent_builder = StateGraph(ResearcherState, output_schema=ResearcherOutputState)
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)
agent_builder.add_node("compress_research", compress_research)
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges("llm_call", should_continue,
                                    {"tool_node": "tool_node", "compress_research": "compress_research"})
agent_builder.add_edge("tool_node", "llm_call")  # loop back for more research
agent_builder.add_edge("compress_research", END)

researcher_agent = agent_builder.compile()

# Print the graph architecture (required in the submission)
print("=" * 60)
print("GRAPH ARCHITECTURE")
print("=" * 60)
print(researcher_agent.get_graph(xray=True).draw_ascii())
try:
    display(Image(researcher_agent.get_graph(xray=True).draw_mermaid_png()))
    with open("module2_research_agent_graph.png", "wb") as f:
        f.write(researcher_agent.get_graph(xray=True).draw_mermaid_png())
except Exception as e:
    print(f"[could not render PNG image: {e}]")


if __name__ == "__main__":
    topic = input("\nEnter your research topic: ")
    result = researcher_agent.invoke(
        {"researcher_messages": [HumanMessage(content=topic)], "research_topic": topic},
        config=config,
    )
    print("\n### Compressed Research ###\n")
    print(result["compressed_research"])