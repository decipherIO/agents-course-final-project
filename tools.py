import os
import io
import re
import contextlib
import ast
import traceback
import wikipedia

from pathlib import Path
from html2text import HTML2Text
from helpers import get_hash
from bs4 import BeautifulSoup
from openai import OpenAI
from typing import Any, Dict, Tuple, List
from pipelines import get_vector_store, get_string_pipeline, get_html_pipeline
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.llms.openrouter import OpenRouter
from llama_index.embeddings.openai import OpenAIEmbedding, OpenAIEmbeddingModelType
from llama_index.core.vector_stores.types import MetadataFilters, MetadataFilter, FilterOperator


# Mathematical Tools
class MathCalculatorToolSpec(BaseToolSpec):

    """Mathematical Calculator tool spec"""

    spec_functions = ["add", "subtract", "multiply", "divide", "modulus", "square_root", "exponent"]

    def __init__(self) -> None:
        """Initializes the Mathematical Calculator tool spec."""

    def add(self, a: int | float, b: int | float) -> int | float:
        """
        Adds two ingeters or floats

        Args:
            a (int or float): A integer or float
            b (int or float): A integer or float

        """
        return a + b
    
    def subtract(self, a: int | float, b: int | float) -> int | float:
        """
        Subtracts two ingeters or floats. Subtract b from a

        Args:
            a (int or float): A integer or float
            b (int or float): A integer or float

        """
        return a - b
    
    def multiply(self, a: int | float, b: int | float) -> int | float:
        """
        Multiplys two ingeters or floats

        Args:
            a (int or float): A integer or float
            b (int or float): A integer or float

        """
        return a * b
    
    def divide(self, a: int | float, b: int | float) -> int | float:
        """
        Divides two numbers. Divides a by b

        Args:
            a (int or float): A integer or float
            b (int or float): A integer or float

        """
        if b == 0:
            raise ValueError("Cannot divide by 0")
        return a // b
    
    def modulus(self, a: int | float, b: int | float) -> int | float:
        """
        Finds the remainder of a when divided by b

        Args:
            a (int or float): A integer or float
            b (int or float): A integer or float

        """
        if b == 0:
            raise ValueError("Cannot divide by 0")
        return a % b
    
    def square_root(self, n: int | float) -> int:
        """
        Finds the square root of a number n

        Args:
            n (int or float): A integer or float

        """
        x = n
        while x**2 > n:
            x = (x + n // x) // 2
        return x
    
    def exponent(self, a: int | float, b: int | float) -> int | float:
        """
        Calculates the a to the power of b

        Args:
            a (int or float): A integer or float
            b (int or float): A integer or float

        """
        return a ** b
    

### Research Tools

class WikipediaToolSpec(BaseToolSpec):

    """Wikipedia tool spec"""

    spec_functions = ["search_for_pages", "query_page"]

    def __init__(self) -> None:
        """Initializes the Wikipedia tool spec."""
        self.vector_store = get_vector_store("wikipedia")
        self.pipeline = get_string_pipeline(self.vector_store)
        embed_model = OpenAIEmbedding(model=OpenAIEmbeddingModelType.TEXT_EMBED_3_SMALL, api_key=os.getenv("OPENAI_API_KEY"))
        self.index = VectorStoreIndex.from_vector_store(
            vector_store=self.vector_store, embed_model=embed_model
        )


    def _get_page_documents(self, page_title: str, page_text: str) -> List[Document]:
        """
        Recursively parse sections and subsections

        Args:
            page_title (str): The name of the wikipedia page
            page_text (str): The contents of the wikipedia page

        Returns:
            [Document]: A list of documents containing the contents of the wikipedia page
        """
        page_hash = get_hash(page_title)
        # Pattern to match section headers
        pattern = r'(?=^[^[\n]*\[edit\])'
        sections = re.split(pattern, page_text, flags=re.MULTILINE)

        documents = []
        summary = Document(
            id_ = page_hash,
            text = sections[0],
            metadata = { "title": page_title, "Section": "Summary" }
        )
        documents.append(summary)
        
        # Remove empty first element
        if sections and not sections[0].strip():
            sections = sections[1:]

        for section in sections:
            if not section.strip():
                continue
                
            lines = section.strip().split('\n')
            
            # Extract section title
            title_match = re.match(r'^([^[]+)\[edit\]', lines[0])
            if not title_match:
                continue
                
            title = title_match.group(1).strip()
            content_lines = lines[1:]
            
            # Separate immediate content from subsections
            immediate_content = []
            remaining_content = []
            found_subsection = False
            
            for line in content_lines:
                if re.match(r'^[^[]*\[edit\]', line) and not found_subsection:
                    found_subsection = True
                    remaining_content.append(line)
                elif found_subsection:
                    remaining_content.append(line)
                else:
                    immediate_content.append(line)
            
            # Add immediate content if any
            if immediate_content:
                new_doc = Document(
                    id_ = page_hash,
                    text = ' '.join(immediate_content).strip(),
                    metadata = { "title": page_title, "Section": title }
                )
                documents.append(new_doc)
            
            # Recursively parse subsections if any
            if remaining_content:
                rem_doc = Document(
                    id_ = page_hash,
                    text = ' '.join(remaining_content),
                    metadata = { "title": page_title, "Section": title }
                )
                documents.append(rem_doc)
        
        return documents


    def search_for_pages(self, query: str) -> str:
        """
        Search Wikipedia for a page related to the given query.
        Use this tool to search for pages related to the given query on Wikipedia.
        this tool returns the title of the most relevant page related to the query

        Args:
            query (str): The string to search for

        """
        pages = wikipedia.search(query)
        if len(pages) == 0:
            return "No search results."
        return pages[0]
    
    def query_page(self, wiki_page: str, query: str) -> str:
        """
        Retrieves a single page from wikipedia and answers questions about the given query
        Use this tool after the 'search_for_pages" tool returns a result

        Args:
            wiki_page (str): The page to be queried
            query (str): A question about the wikipedia page

        Returns:
            str: A string containing the answer of the query or a string of the contents of the wikipedia page.
        """
        page = wikipedia.page(wiki_page)
        if page.title != wiki_page:
            return "Could not retrieve the desired wikipedia page. Retrieve the Wikipedia page with the web browser tool"
        page_html = page.html()
        page_soup = BeautifulSoup(page_html, 'html.parser')
        page_text = page_soup.get_text()
        try:
            documents = self._get_page_documents(wiki_page, page_text)
            self.pipeline.run(documents=documents)

            llm = OpenRouter(
                api_key=os.getenv('OPENROUTER_KEY'),
                max_tokens=1080,
                context_window=10096,
                model="openai/gpt-4.1",
            )
            query_engine = self.index.as_query_engine(
                llm=llm,
                similarity_top_k=7,
                response_mode="compact",
            )
            response = query_engine.query(query)
            return str(response)
        except Exception as e:
            print(e)
            return page_text

    
    def _old_query_page(self, wiki_page: str) -> str:
        """
        Retrieves a single page from wikipedia and answers questions about the given query
        Use this tool after the 'search_for_pages" tool returns a result

        Args:
            wiki_page (str): The page to be queried

        Returns:
            str: A string of the wikipedia page.
        """
        page = wikipedia.page(wiki_page)
        page_html = page.html()
        html_converter = HTML2Text()
        html_converter.ignore_links = True
        page_text = html_converter.handle(page_html)
        return page_text


class AudioTranscriptionToolSpec(BaseToolSpec):

    spec_functions = ["convert_audio_to_text"]

    def __init__(self):
        """Initializes the Audio Transcription tool spec"""

    def convert_audio_to_text(self, file_path: str) -> str:

        """
        Converts a audio file to pure text

        Args:
            file_path (str): The file path of the audio file.

        Returns:
            str: The string/text of the converted audio file

        """

        try:
            client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
            audio_file_path = Path(file_path)
            if not audio_file_path.exists():
                return "File does not exists"

            audio_file = open(file_path, "rb")
            transcription = client.audio.transcriptions.create(
                model="gpt-4o-mini-transcribe", 
                file=audio_file
            )
            filename = file_path.split("/")[-1]
            return transcription.text
        except Exception as e:
            print(e)
            return "Audio could not be transcribed"


class YouTubeVideoAnalysisToolSpec(BaseToolSpec):
    """YouTube Video Analysis tool spec"""

    spec_functions = ["ask_youtube_video"]

    def __init__(self):
        """Initializes the YouTube Video Analysis tool spec."""
        
    def ask_youtube_video(self, question_with_url: str) -> str:

        """
        Answers questions about a YouTube video.

        Args:
            question_with_url (str): The question to answer with a url to the youtube video.

        """

        prompt = f"""
            You are an expert video analyst.
            Make a sufficiently detailed description to then be able to answer the question: {question_with_url}
            Make a very precise and detailed description of the content
            appearing in the images, and especially its evolution.
            For example, you may notice: we see dogs and cats, there are German Shepherds and poodles,
            Siamese and Persians, then they are joined by a Malinois, then the poodle leaves.
            Pay close attention to what is simultaneously visible during the video.
            Then, when you have all the elements, answer the quetion.
            Return only your answer, with this prefix: FINAL ANSWER:
        """

        llm = OpenRouter(
            api_key= os.getenv('OPENROUTER_KEY'),
            temperature=0.0,
            max_tokens=580,
            context_window=4096,
            model="google-vertex/us",
        )

        response = llm.complete(question_with_url)
        return str(response)


class WebBrowserToolSpec(BaseToolSpec):
    """WebBrowser tool spec"""

    spec_functions = ["query_webpage"]

    def __init__(self):
        """Initializes the Web Browser tool spec."""
        options = webdriver.FirefoxOptions()
        options.add_argument("--headless")
        options.add_argument("--force-device-scale-factor=1")
        options.add_argument("--window-size=1000,1350")
        options.add_argument("--disable-pdf-viewer")
        options.add_argument("--window-position=0,0")
        self.driver = webdriver.Firefox(options=options)
        self.vector_store = get_vector_store("webpages")
        self.pipeline = get_html_pipeline(self.vector_store)
        embed_model = OpenAIEmbedding(model=OpenAIEmbeddingModelType.TEXT_EMBED_3_SMALL, api_key=os.getenv("OPENAI_API_KEY"))
        self.index = VectorStoreIndex.from_vector_store(
            vector_store=self.vector_store, embed_model=embed_model
        ) 


    def _get_webpage(self, url: str) -> Document:
        """
        Retrieves a given webpage from a url

        Args:
            url (str): The url string of the webpage to retrieve

        Returns:
            Document: A document containing the contents of the webpage

        """

        self.driver.get(url)
        self.driver.implicitly_wait(5)
        page_html = self.driver.page_source
        page_title = self.driver.title
        page_url = self.driver.current_url
        page_hash = f"{get_hash(page_url)}.html"
        return Document(
            id_=page_hash,
            text=page_html,
            metadata={ "id_": page_hash, "url": page_url, "title": page_title }
        )


    def query_webpage(self, url: str, query: str) -> str:
        """
        Retrieves a given webpage from a url and asks a question about the webpage. Returns a answer to the question

        Args:
            url (str): A url string of the webpage to query
            query (str): A question to ask about the webpage

        Returns:
            answer (str): A string with possible relevant answer to the query

        """

        page_doc = self._get_webpage(url)
        documents = [page_doc]
        self.pipeline.run(documents=documents)
        llm = OpenRouter(
            api_key=os.getenv('OPENROUTER_KEY'),
            max_tokens=1080,
            context_window=10096,
            model="openai/gpt-4.1"
        )
        filters = MetadataFilters(
            filters=[
                MetadataFilter(key="id_", operator=FilterOperator.EQ, value=page_doc.id_)
            ]
        )
        query_engine = self.index.as_query_engine(
            llm=llm,
            similarity_top_k=7,
            response_mode="compact",
            filters=filters,
        )
        response = query_engine.query(query)
        return str(response)
    


class SimpleCodeExecutor:
    """
    A simple code executor that runs Python code with state persistence.

    This executor maintains a global and local state between executions,
    allowing for variables to persist across multiple code runs.

    NOTE: not safe for production use! Use with caution.
    """

    def __init__(self, locals: Dict[str, Any], globals: Dict[str, Any]):
        """
        Initialize the code executor.

        Args:
            locals: Local variables to use in the execution context
            globals: Global variables to use in the execution context
        """
        # State that persists between executions
        self.globals = globals
        self.locals = locals

    def execute(self, code: str) -> Tuple[bool, str, Any]:
        """
        Execute Python code and capture output and return values.

        Args:
            code: Python code to execute

        Returns:
            Dict with keys `success`, `output`, and `return_value`
        """
        # Capture stdout and stderr
        stdout = io.StringIO()
        stderr = io.StringIO()

        output = ""
        return_value = None
        try:
            # Execute with captured output
            with contextlib.redirect_stdout(
                stdout
            ), contextlib.redirect_stderr(stderr):
                # Try to detect if there's a return value (last expression)
                try:
                    tree = ast.parse(code)
                    last_node = tree.body[-1] if tree.body else None

                    # If the last statement is an expression, capture its value
                    if isinstance(last_node, ast.Expr):
                        # Split code to add a return value assignment
                        last_line = code.rstrip().split("\n")[-1]
                        exec_code = (
                            code[: -len(last_line)]
                            + "\n__result__ = "
                            + last_line
                        )

                        # Execute modified code
                        exec(exec_code, self.globals, self.locals)
                        return_value = self.locals.get("__result__")
                    else:
                        # Normal execution
                        exec(code, self.globals, self.locals)
                except:
                    # If parsing fails, just execute the code as is
                    exec(code, self.globals, self.locals)

            # Get output
            output = stdout.getvalue()
            if stderr.getvalue():
                output += "\n" + stderr.getvalue()

        except Exception as e:
            # Capture exception information
            output = f"Error: {type(e).__name__}: {str(e)}\n"
            output += traceback.format_exc()

        if return_value is not None:
            output += "\n\n" + str(return_value)

        return output


# Helper Functions
def get_code_executor():

    calculator = MathCalculatorToolSpec()

    calc_funcs = {
        name: getattr(calculator, name) for name in calculator.spec_functions
    }

    code_executor = SimpleCodeExecutor(
        # give access to our functions defined above
        locals=calc_funcs,
        globals={
            # give access to all builtins
            "__builtins__": __builtins__,
            # give access to numpy
            "np": __import__("numpy"),
            "pd": __import__("pandas")
        },
    )

    return code_executor