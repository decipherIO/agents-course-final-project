import os
import requests
import hashlib
from pathlib import Path
from langfuse import get_client, Langfuse
from selenium import webdriver
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
from llama_index.core.workflow.handler import WorkflowHandler
from llama_index.core.agent.workflow import AgentStream, AgentInput, AgentOutput, ToolCallResult, ToolCall


DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

# Downloads the file for a task and returns the file path
def download_task_file(task_id: str) -> str:
    try:
        api_url = DEFAULT_API_URL
        url = f"{api_url}/files/{task_id}"
        download_path = Path("./downloads")
        filename = url.split('/')[-1]
        file_path = list(download_path.glob(f"{filename}.*"))
        if file_path:
            return file_path[0]
        
        response = requests.get(url, stream=True)

        cd = response.headers.get('Content-Disposition')
        if cd and 'filename=' in cd:
            original_name = cd.split('filename=')[-1].strip('";')
        else:
            original_name = filename

        save_path = download_path / original_name
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return str(save_path)

    except Exception as e:
        print(e)
        return e
    

def setup_langfuse() -> Langfuse | None:
    langfuse_host = os.getenv('LANGFUSE_HOST')
    langfuse_pk = os.getenv('LANGFUSE_PUBLIC_KEY')
    langfuse_sk = os.getenv('LANGFUSE_SECRET_KEY')

    try:
        if langfuse_host is not None and langfuse_pk is not None and langfuse_sk is not None:
            langfuse = get_client()
            # Verify connection
            if langfuse.auth_check():
                print("Langfuse client is authenticated and ready!")
                # Initialize LlamaIndex instrumentation
                LlamaIndexInstrumentor().instrument()
                return langfuse
            else:
                print("Langfuse authentication failed. Please check your credentials and host.")
        else:
            print("Langfuse variables not set")
    except Exception as e:
        print("Error connecting to langfuse client")
        print(e)
        

async def print_agent_events(handler: WorkflowHandler) -> None:
    async for event in handler.stream_events():
            if isinstance(event, AgentStream):
                print(event.delta, end="", flush=True)
                print(event.response)  # the current full response
                print(event.raw)  # the raw llm api response
                print(event.current_agent_name)  # the current agent name
            elif isinstance(event, AgentInput):
                print(event.input)  # the current input messages
                print(event.current_agent_name)  # the current agent name
            elif isinstance(event, AgentOutput):
                print(event.response)  # the current full response
                print(event.tool_calls)  # the selected tool calls, if any
                print(event.raw)  # the raw llm api response
            elif isinstance(event, ToolCallResult):
                print(event.tool_name)  # the tool name
                print(event.tool_kwargs)  # the tool kwargs
                print(event.tool_output)  # the tool output
            elif isinstance(event, ToolCall):
                print(event.tool_name)  # the tool name
                print(event.tool_kwargs)  # the tool kwargs


def get_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()

def get_webdriver():
    options = webdriver.FirefoxOptions()
    options.add_argument("--headless")
    options.add_argument("--force-device-scale-factor=1")
    options.add_argument("--window-size=1000,1350")
    options.add_argument("--disable-pdf-viewer")
    options.add_argument("--window-position=0,0")
    driver = webdriver.Firefox(options=options)
    return driver