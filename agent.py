import os
import yaml
from dotenv import load_dotenv
from llama_index.core import PromptTemplate
from llama_index.core.workflow import Context
from llama_index.core.agent.workflow import AgentWorkflow, ReActAgent, CodeActAgent
from llama_index.tools.brave_search import BraveSearchToolSpec
from llama_index.llms.openrouter import OpenRouter


from tools import (
    AudioTranscriptionToolSpec,
    ChessToolSpec,
    MathCalculatorToolSpec,
    WebBrowserToolSpec,
    WikipediaToolSpec,
    YouTubeVideoAnalysisToolSpec,
    get_code_executor,
)

load_dotenv()


audiotranscription_tool = AudioTranscriptionToolSpec().to_tool_list()
chess_tool = ChessToolSpec().to_tool_list()
mathematical_tool = MathCalculatorToolSpec().to_tool_list()
wikipedia_tool = WikipediaToolSpec().to_tool_list()
youtube_analysis_tool = YouTubeVideoAnalysisToolSpec().to_tool_list()
webbrowser_tool = WebBrowserToolSpec().to_tool_list()
bravesearch_tool = BraveSearchToolSpec(api_key=os.getenv('BRAVE_KEY')).to_tool_list()

research_tools = bravesearch_tool + webbrowser_tool + wikipedia_tool + youtube_analysis_tool
programming_tools = chess_tool + mathematical_tool
general_tools = audiotranscription_tool

_yaml_path = os.path.join(os.path.dirname(__file__), "prompts.yaml")
with open(_yaml_path, "r", encoding="utf-8") as f:
    _prompts = yaml.safe_load(f)


def build_code_agent() -> CodeActAgent:

    _code_prompts = _prompts['code_agent']
    _code_prompt = f"{_code_prompts['agent']}{_code_prompts['reasoning']}{_code_prompts['answer_guidelines']}{_prompts['answer_format']}{_code_prompts['final_reminder']}"

    code_llm = OpenRouter(
        api_key=os.getenv('OPENROUTER_KEY'),
        max_tokens=1080,
        context_window=5300,
        model="anthropic/claude-sonnet-4",
    )

    code_executor = get_code_executor()
    agent = CodeActAgent(
        code_execute_fn=code_executor.execute,
        name="coder",
        description="Writes and Executes Code. Good for data analysis of spreadsheets, performing basic mathematical calculations and dealing with questions related to sets. Chess master empowered with a chess engine to solve chess related puzzles",
        system_prompt=str(_code_prompt),
        llm=code_llm,
        tools=programming_tools,
        # can_handoff_to=["general"]
    )

    return agent


def build_research_agent() -> ReActAgent:

    research_llm = OpenRouter(
        api_key=os.getenv('OPENROUTER_KEY'),
        max_tokens=5080,
        context_window=35096,
        # model="openai/gpt-4.1",
        model="google/gemini-2.5-flash",
    )

    agent = ReActAgent(
        name="researcher",
        description="Performs research on various topics",
        llm=research_llm,
        tools=research_tools,
        can_handoff_to=["general"]
    )
    research_agent_prompt = f"{_prompts['research_agent']}{_prompts['agent_reasoning']}{_prompts['answer_format']}{_prompts['current_conversation']}"
    research_agent_prompt_temp = PromptTemplate(template=str(research_agent_prompt))
    agent.update_prompts({"react_header": research_agent_prompt_temp})

    return agent


def build_agent() -> tuple[AgentWorkflow, Context]:

    code_agent = build_code_agent()
    research_agent = build_research_agent()

    general_llm = OpenRouter(
        api_key=os.getenv('OPENROUTER_KEY'),
        max_tokens=3580,
        context_window=5596,
        model="openai/gpt-4.1",
        # model="qwen/qwen3-235b-a22b-thinking-2507",
        # model="google/gemini-2.5-flash",
        # model="google/gemini-2.0-flash-001",
    )

    general_agent = ReActAgent(
        name="general",
        description="Performs general tasks",
        tools=general_tools,
        llm=general_llm,
        can_handoff_to=["researcher", "coder"]
    )

    general_agent_prompt = f"{_prompts['general_agent']}{_prompts['agent_reasoning']}{_prompts['answer_format']}{_prompts['current_conversation']}"
    general_agent_prompt_temp = PromptTemplate(template=str(general_agent_prompt))
    general_agent.update_prompts({"react_header": general_agent_prompt_temp})

    agent = AgentWorkflow(agents=[general_agent, research_agent, code_agent], root_agent="general")

    ctx = Context(agent)

    return agent, ctx