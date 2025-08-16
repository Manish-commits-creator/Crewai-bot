from crewai import Agent
from crew.config import MODEL, CREW_VERBOSE
from crew.tools.web_search_tool import serpapi_search
from crew.tools.rag_tool import RAGTool
from crew.tools.code_writer_tool import CodeWriterTool

# All agents share the same model via LiteLLM
COMMON = dict(
    llm=MODEL,
    verbose=CREW_VERBOSE,
    allow_delegation=False,
)

def make_parser_agent():
    return Agent(
        role="Parser Agent",
        goal="Turn user text into structured intent JSON",
        backstory="Expert product analyst who writes crisp, strict JSON schemas.",
        tools=[],  # pure reasoning
        **COMMON
    )

def make_rag_agent(store_path: str):
    return Agent(
        role="Retriever/RAG Agent",
        goal="Search web and perform dense retrieval using Gemini embeddings.",
        backstory="A relentless researcher skilled at finding reliable sources.",
        tools=[serpapi_search(), RAGTool(store_path=store_path)],
        **COMMON
    )

def make_summarizer_agent():
    return Agent(
        role="Compressor/Summarizer",
        goal="Reduce to only actionable key facts with citations.",
        backstory="Technical editor who hates fluff and keeps only signal.",
        tools=[],  # pure reasoning
        **COMMON
    )

def make_coder_agent():
    return Agent(
        role="Coding/Problem Solver",
        goal="Write clean, working code that satisfies acceptance criteria.",
        backstory="Seasoned software engineer with a bias for simplicity.",
        tools=[CodeWriterTool()],
        **COMMON
    )

def make_supervisor_agent():
    return Agent(
        role="Root Agent",
        goal="Plan and orchestrate Parser → RAG → Summarizer → Coder and deliver the final bundle.",
        backstory="Experienced tech lead who coordinates specialists efficiently.",
        tools=[serpapi_search(), RAGTool(store_path=".memory"), CodeWriterTool()],
        **COMMON
    )
