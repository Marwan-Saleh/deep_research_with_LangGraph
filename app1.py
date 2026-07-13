import os
import sys
import uuid
from datetime import datetime
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

from IPython.display import Image, display
from langchain_core.messages import AIMessage, HumanMessage, convert_to_messages, get_buffer_string
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

DATASET_NAME = "deep_research_scoping"

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)


def make_config(thread_id: str) -> dict:
    return {
        "configurable": {"thread_id": thread_id},
        "run_name": "Research Scope Assistant",
        "tags": ["module1", "scope", "langgraph", "assignment"],
    }


def get_today_str() -> str:
    return datetime.now().strftime("%a %b %d, %Y")


class ClarifyWithUser(BaseModel):
    need_clarification: bool = Field(description="True if more information is required")
    question: str = Field(description="Question to ask the user if clarification is needed")
    verification: str = Field(description="Confirmation message that research will start")


class ResearchQuestion(BaseModel):
    research_brief: str = Field(description="A detailed research brief to guide the research")


class ResearchState(MessagesState):
    research_brief: str


def clarify_with_user(state: ResearchState) -> Command[Literal["write_research_brief", "__end__"]]:
    """Ask ONE clarifying question if needed, otherwise confirm and continue."""
    structured_llm = llm.with_structured_output(ClarifyWithUser)
    decision = structured_llm.invoke(
        f"These are the messages exchanged so far with the user asking for a research report:\n"
        f"<Messages>\n{get_buffer_string(state['messages'])}\n</Messages>\n"
        f"Today's date is {get_today_str()}.\n\n"
        "Assess whether you need to ask ONE clarifying question, or if the user already "
        "provided enough information to start research.\n"
        "IMPORTANT: if you already asked a clarifying question in the messages history, "
        "you almost always do not need to ask another one.\n"
        "Don't ask about details the user already provided."
    )
    if decision.need_clarification:
        # Stop and return the question; the checkpointer lets the next invoke
        # on the same thread_id continue this conversation.
        return Command(update={"messages": [AIMessage(content=decision.question)]}, goto=END)
    return Command(update={"messages": [AIMessage(content=decision.verification)]}, goto="write_research_brief")


def write_research_brief(state: ResearchState) -> dict:
    """Turn the whole conversation into a detailed research brief."""
    structured_llm = llm.with_structured_output(ResearchQuestion)
    response = structured_llm.invoke(
        f"Based on the conversation below, write a detailed research brief that will "
        f"guide a research agent.\n<Messages>\n{get_buffer_string(state['messages'])}\n</Messages>\n"
        f"Today's date is {get_today_str()}.\n\n"
        "Rules:\n"
        "- Include ALL criteria the user mentioned.\n"
        "- Do NOT invent criteria the user did not state; treat unstated details as open.\n"
        "- If the user expressed openness beyond a preference (e.g. \"I like X, but I'm open to "
        "other options too\"), preserve that openness explicitly. Do NOT collapse it into a "
        "brief that scopes the research to only the preferred option(s).\n"
        '- Write it in first person ("I want a report on...").'
    )
    return {"research_brief": response.research_brief}


builder = StateGraph(ResearchState)
builder.add_node("clarify_with_user", clarify_with_user)
builder.add_node("write_research_brief", write_research_brief)
builder.add_edge(START, "clarify_with_user")
builder.add_edge("write_research_brief", END)

# Checkpointer -> the graph remembers each thread's conversation
graph = builder.compile(checkpointer=InMemorySaver())

# Print the graph architecture (required in the submission)
print("=" * 60)
print("GRAPH ARCHITECTURE")
print("=" * 60)
print(graph.get_graph().draw_ascii())          # ASCII view in the terminal
try:
    display(Image(graph.get_graph().draw_mermaid_png()))   # image in notebooks
    with open("module1_scoping_graph.png", "wb") as f:                        # saved for the README
        f.write(graph.get_graph().draw_mermaid_png())
except Exception as e:
    print(f"[could not render PNG image: {e}]")


def run_demo() -> None:
    config = make_config(str(uuid.uuid4()))

    print("### Turn 1: vague request ###")
    result = graph.invoke(
        {"messages": [HumanMessage(content="I want to research Artificial Intelligence.")]},
        config=config,
    )
    for m in result["messages"]:
        print(f"[{m.type}] {m.content}\n")

    print("### Turn 2: user clarifies (same conversation thread) ###")
    result = graph.invoke(
        {"messages": [HumanMessage(content=(
            "I want to focus on how AI is used in healthcare diagnostics, "
            "for a university report, using recent sources."
        ))]},
        config=config,
    )
    for m in result["messages"]:
        print(f"[{m.type}] {m.content}\n")

    if result.get("research_brief"):
        print("### Generated Research Brief ###")
        print(result["research_brief"])



BRIEF_CRITERIA_PROMPT = """You are an expert research brief evaluator.
Determine if the research brief adequately captures the specific success criterion.

<criterion>{criterion}</criterion>
<research_brief>{research_brief}</research_brief>

CAPTURED if the brief explicitly mentions the criterion or expresses the same intent.
NOT CAPTURED if it is absent, partial, or contradicted. When in doubt, lean toward NOT CAPTURED."""

BRIEF_HALLUCINATION_PROMPT = """You are a meticulous auditor of research briefs.
Check whether the brief makes any assumptions BEYOND what the user explicitly said in the conversation below.

The <conversation> is the source of truth. The <user_provided_criteria> list is only a partial,
hand-written summary of the conversation and may be missing details the user actually said — do NOT
flag something as an assumption just because it is absent from that list. Only flag it as an assumption
if it is also absent from the conversation.

<conversation>{conversation}</conversation>
<research_brief>{research_brief}</research_brief>
<user_provided_criteria>{success_criteria}</user_provided_criteria>

You MUST return a valid JSON object.

The field `no_assumptions` MUST be a JSON boolean.

Correct:
{{
  "no_assumptions": true,
  "reasoning": "..."
}}

Incorrect:
{{
  "no_assumptions": "True"
}}

Return ONLY valid JSON."""


class Criteria(BaseModel):
    reasoning: str = Field(description="Why this criteria is or isn't captured, with evidence from the brief")
    is_captured: bool = Field(description="Whether this criteria is adequately captured in the research brief")


class NoAssumptions(BaseModel):
    reasoning: str = Field(description="Explanation, including any assumptions found (or confirmation of none)")
    no_assumptions: bool = Field(description="True if the brief only includes info the user explicitly gave")


def _build_eval_dataset(client) -> None:
    conversation_1 = [
        HumanMessage(content="What's the best way to invest $50,000 for retirement?"),
        AIMessage(content=(
            "Could you provide more information? Your current age or desired retirement age, "
            "your risk tolerance, preferred investment types, and whether you invest through "
            "a tax-advantaged account."
        )),
        HumanMessage(content=(
            "I'm 25 and I want to retire by 45. My risk tolerance is high right now but I think "
            "will decrease over time. I have heard that stocks and ETFs are a good choice, but "
            "I'm open to anything. And I already have a 401k, but this would just be through a "
            "regular brokerage account."
        )),
    ]
    criteria_1 = [
    "Current age is 25",
    "Desired retirement age is 45",
    "Current risk tolerance is high",
    "Risk tolerance is expected to decrease over time",
    "Interested in investing in stocks and ETFs",
    "Open to forms of investment beyond stocks and ETFs",
    "Investment account is a regular brokerage account",
    "Already has a 401k",
]
    conversation_2 = [
        HumanMessage(content="I am looking for an apartment in NYC, can you help me?"),
        AIMessage(content=(
            "Could you specify your preferences? Desired neighborhoods, number of "
            "bedrooms/bathrooms, budget, amenities, and move-in date."
        )),
        HumanMessage(content=(
            "I'd prefer to live in Chelsea, Flatiron, or West Village. I'm looking for a 2 bed 2 "
            "bath, and I am looking for monthly rent below 7k. I'd like this to be a doorman "
            "building and have an in unit washer and dryer, but it's okay if there's no washer "
            "dryer. It's a plus if the building has a gym. And I'd like to move in in September 2025."
        )),
    ]
    criteria_2 = [
    "Looking for an apartment in NYC",
    "Looking for a 2 bed 2 bath apartment in Chelsea, Flatiron, or West Village",
    "Monthly rent below 7k",
    "Should be in a doorman building",
    "Ideally have an in unit washer and dryer but not strict",
    "Ideally have a gym but not strict",
    "Move in date is September 2025",
]
    examples = [
        {"inputs": {"messages": conversation_1}, "outputs": {"criteria": criteria_1}},
        {"inputs": {"messages": conversation_2}, "outputs": {"criteria": criteria_2}},
    ]

    if client.has_dataset(dataset_name=DATASET_NAME):
        # Dataset already exists (e.g. from an earlier run/notebook) - resync its examples
        # so the reference criteria always match what's defined above, instead of silently
        # evaluating against a stale/incomplete criteria list.
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
        existing = list(client.list_examples(dataset_id=dataset.id))
        if existing:
            client.delete_examples(example_ids=[e.id for e in existing])
    else:
        dataset = client.create_dataset(
            dataset_name=DATASET_NAME,
            description="A dataset that measures the quality of research briefs generated from an input conversation",
        )

    client.create_examples(dataset_id=dataset.id, examples=examples)


def _evaluate_success_criteria(outputs: dict, reference_outputs: dict) -> dict:
    """LLM-as-judge: what fraction of the success criteria does the brief capture?"""
    judge = llm.with_structured_output(Criteria)
    evaluations = [
        (c, judge.invoke(BRIEF_CRITERIA_PROMPT.format(research_brief=outputs["research_brief"], criterion=c)))
        for c in reference_outputs["criteria"]
    ]
    captured = sum(1 for _, r in evaluations if r.is_captured)
    return {
        "key": "success_criteria_score",
        "score": captured / len(evaluations) if evaluations else 0.0,
        "comment": str([{"criteria": c, "captured": r.is_captured, "reasoning": r.reasoning} for c, r in evaluations]),
    }


def _evaluate_no_assumptions(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """LLM-as-judge: does the brief invent details the user never said in the conversation?"""

    judge = llm.with_structured_output(
        NoAssumptions,
        method="json_mode"
    )

    prompt = BRIEF_HALLUCINATION_PROMPT.format(
        conversation=get_buffer_string(convert_to_messages(inputs["messages"])),
        research_brief=outputs["research_brief"],
        success_criteria="\n".join(reference_outputs["criteria"]),
    )

    response = judge.invoke(prompt)

    return {
        "key": "no_assumptions_score",
        "score": response.no_assumptions,
        "comment": response.reasoning,
    }

def run_eval() -> None:
    from langsmith import Client

    client = Client(api_key=os.getenv("LANGSMITH_API_KEY"))
    _build_eval_dataset(client)
    eval_graph = builder.compile()  # fresh graph without checkpointer

    client.evaluate(
        lambda inputs: eval_graph.invoke(inputs),
        data=DATASET_NAME,
        evaluators=[_evaluate_success_criteria, _evaluate_no_assumptions],
        experiment_prefix="Deep Research Scoping",
    )
    print("Evaluation submitted. Check your LangSmith project for results.")


if __name__ == "__main__":
    run_demo()
    if "--eval" in sys.argv:
        print("\n# Running LangSmith evaluation (requires LANGSMITH_API_KEY) #\n")
        run_eval()