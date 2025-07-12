import os
import wikipedia

from typing import Any, Dict, Tuple
import io
import contextlib
import ast
import traceback

from pathlib import Path
from html2text import HTML2Text
from openai import OpenAI
from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.llms.openrouter import OpenRouter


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
    
    def query_page(self, wiki_page: str) -> str:
        """
        Retrieves a single page from wikipedia and answers questions about the given query
        Use this tool after the 'search_for_pages" tool returns a result

        Args:
            wiki_page (str): The page to be queried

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
            model="google/gemini-2.5-pro-preview",
        )

        response = llm.complete(question_with_url)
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