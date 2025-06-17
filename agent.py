import os

from dotenv import load_dotenv
from llama_index.core.workflow import Context
from llama_index.core.agent.workflow import AgentWorkflow
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.tools.tavily_research import TavilyToolSpec
# from llama_index.tools.brave_search import BraveSearchToolSpec
from llama_index.tools.duckduckgo import DuckDuckGoSearchToolSpec

load_dotenv()

tavily_tool = TavilyToolSpec(api_key=os.getenv('TAVILY_KEY')).to_tool_list()
duckducksearch_tool = DuckDuckGoSearchToolSpec().to_tool_list()
# brave_search_tool = 
tools = duckducksearch_tool + tavily_tool

llm = GoogleGenAI(model="gemini-2.0-flash")

prompt = """
    You are a helpful AI agent who can answer any question you have been provided by the user.
"""


# Create Alfred, our gala agent, with the guest info tool
agent = AgentWorkflow.from_tools_or_functions(
    tools_or_functions=tools,
    llm=llm,
    system_prompt=prompt,
)

def build_agent():
    # Create Alfred, our gala agent, with the guest info tool
    agent = AgentWorkflow.from_tools_or_functions(
        tools_or_functions=tools,
        llm=llm,
        system_prompt=prompt,
    )
    return agent