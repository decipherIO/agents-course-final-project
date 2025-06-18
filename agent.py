import os

from dotenv import load_dotenv
from llama_index.core.workflow import Context
from llama_index.core.agent.workflow import AgentWorkflow, ReActAgent
from llama_index.tools.tavily_research import TavilyToolSpec
# from llama_index.tools.brave_search import BraveSearchToolSpec
from llama_index.tools.duckduckgo import DuckDuckGoSearchToolSpec
from llama_index.llms.openrouter import OpenRouter

load_dotenv()

tavily_tool = TavilyToolSpec(api_key=os.getenv('TAVILY_KEY')).to_tool_list()
duckducksearch_tool = DuckDuckGoSearchToolSpec().to_tool_list()
# brave_search_tool = 
tools = duckducksearch_tool + tavily_tool

llm = OpenRouter(
    api_key=os.getenv('OPENROUTER_KEY'),
    max_tokens=580,
    context_window=4096,
    model="google/gemini-2.0-flash-001",
)

prompt = """
    You are a general AI assistant. I will ask you a question. Report your thoughts, and finish your answer with the following template: FINAL ANSWER: [YOUR FINAL ANSWER].
    YOUR FINAL ANSWER should be a number OR as few words as possible OR a comma separated list of numbers and/or strings.
    If you are asked for a number, don't use comma to write your number neither use units such as $ or percent sign unless specified otherwise.
    If you are asked for a string, don't use articles, neither abbreviations (e.g. for cities), and write the digits in plain text unless specified otherwise.
    If you are asked for a comma separated list, apply the above rules depending of whether the element to be put in the list is a number or a string.
"""


def build_agent():
    agent = AgentWorkflow.from_tools_or_functions(
        tools_or_functions=tools,
        llm=llm,
        system_prompt=prompt,
    )
    # agent = ReActAgent(tools=tools, llm=llm, prompt=prompt)
    return agent