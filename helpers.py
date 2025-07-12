import os
import requests
import secrets
from pathlib import Path
from langfuse import get_client, Langfuse
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor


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
    except:
        print("Error connecting to langfuse client")
        