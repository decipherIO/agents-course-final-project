import os
import io
import re
import contextlib
import ast
import traceback
import wikipedia
import shutil
import mimetypes
import base64
import requests
import chess

from pathlib import Path
from helpers import get_hash, get_webdriver
from bs4 import BeautifulSoup
from openai import OpenAI
from typing import Any, Dict, Tuple, List
from pipelines import get_vector_store, get_string_pipeline, get_html_pipeline
from stockfish import Stockfish
from youtube_transcript_api import YouTubeTranscriptApi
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

    spec_functions = ["wikipedia_search", "query_wikipedia_page"]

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
            text = sections[0],
            metadata = { "wiki_hash": page_hash, "title": page_title, "Section": "Summary" }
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
                    text = ' '.join(immediate_content).strip(),
                    metadata = { "wiki_hash": page_hash, "title": page_title, "Section": title }
                )
                documents.append(new_doc)
            
            # Recursively parse subsections if any
            if remaining_content:
                rem_doc = Document(
                    text = ' '.join(remaining_content),
                    metadata = { "wiki_hash": page_hash, "title": page_title, "Section": title }
                )
                documents.append(rem_doc)
        
        return documents


    def wikipedia_search(self, query: str) -> List[str]:
        """
        Search Wikipedia for a page related to the given query.
        This tool returns the title of the most relevant page related to the query

        Args:
            query (str): The string to search for

        Returns
            [str]: A list of strings with each string being a single wikipedia page

        """
        pages = wikipedia.search(query)
        if len(pages) == 0:
            return "No search results."
        return pages[:3]
    

    def query_wikipedia_page(self, wiki_page: str, query: str) -> str:
        """
        Retrieves a single page from wikipedia and answers questions about the given query. Raises an error if no such page exists.
        If a error is raised search for the wikipedia page on the web and use the `query_webpage` tool to query the webpage instead of this tool.

        Args:
            wiki_page (str): The page to be queried
            query (str): A question about the wikipedia page

        Returns:
            str: A string containing the answer of the query or a string of the contents of the wikipedia page.
        """

        wiki_hash = get_hash(wiki_page)
        try:
            
            filters = MetadataFilters(
                filters=[
                    MetadataFilter(key="wiki_hash", operator=FilterOperator.EQ, value=wiki_hash)
                ]
            )
            llm = OpenRouter(
                api_key=os.getenv('OPENROUTER_KEY'),
                max_tokens=1024,
                context_window=16384,
                temperature=0,
                model="openai/gpt-4.1",
            )
            query_engine = self.index.as_query_engine(
                llm=llm,
                similarity_top_k=5,
                response_mode="compact",
                filters=filters
            )
            response = query_engine.query(query)
            if len(response.source_nodes) == 0:
                page = wikipedia.page(wiki_page)
                if page.title != wiki_page:
                    raise ValueError("Error: Could not retrieve the wikipedia page.")
                page_html = page.html()
                page_soup = BeautifulSoup(page_html, 'html.parser')
                page_text = page_soup.get_text()
                documents = self._get_page_documents(wiki_page, page_text)
                self.pipeline.run(documents=documents)
                response = query_engine.query(query)

            return str(response)
        except ValueError as ve:
            raise ve
        except Exception as e:
            print(e)
            return page_text

    
class AudioTranscriptionToolSpec(BaseToolSpec):

    spec_functions = ["transcribe"]

    def __init__(self):
        """Initializes the Audio Transcription tool spec"""

    def transcribe(self, file_path: str) -> str:

        """
        Converts a audio file to pure text. Supports mp3, mp4, mpeg, mpga, m4a, wav, and webm formats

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
            raise Exception("Audio could not be transcribed")


class YouTubeVideoAnalysisToolSpec(BaseToolSpec):
    """YouTube Video Analysis tool spec"""

    spec_functions = ["get_youtube_transcript"]

    YOUTUBE_URL_PATTERNS = [
        r"^https?://(?:www\.)?youtube\.com/watch\?v=([\w-]+)",
        r"^https?://(?:www\.)?youtube\.com/embed/([\w-]+)",
        r"^https?://youtu\.be/([\w-]+)",  # youtu.be does not use www
    ]

    def __init__(self):
        """Initializes the YouTube Video Analysis tool spec."""

    def _is_youtube_video(self, url: str) -> bool:
        """
        Returns whether the passed in `url` matches the various YouTube URL formats.
        """
        for pattern in self.YOUTUBE_URL_PATTERNS:
            if re.search(pattern, url):
                return True
        return False
    
    def _extract_video_id(self, yt_url: str) -> str | None:
        for pattern in self.YOUTUBE_URL_PATTERNS:
            match = re.search(pattern, yt_url)
            if match:
                return match.group(1)

        # return None if no match is found
        return None
    
    def get_youtube_transcript(self, url: str) -> List[Document]:
        """
        Retrieves the transcript of a YouTube video.

        Args:
            url (str): The url of the YouTube video

        Return:
            Document: A document containing the transcript of the YouTube video

        """
        if not self._is_youtube_video(url):
            raise ValueError("The url is not a link to a YouTube video")
        
        video_id = self._extract_video_id(url)
        ytt_api = YouTubeTranscriptApi()
        f_transcript = ytt_api.fetch(video_id)

        documents = []

        for snippet in f_transcript.snippets:
            doc = Document(
                text=snippet.text,
                metadata={ "start": snippet.start, "duration": snippet.duration, "video_id": video_id, "url": url }
            )
            documents.append(doc)
        
        return documents

        
class WebBrowserToolSpec(BaseToolSpec):
    """WebBrowser tool spec"""

    spec_functions = ["query_webpage"]

    def __init__(self):
        """Initializes the Web Browser tool spec."""
        self.driver = get_webdriver()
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
        page_hash = f"{get_hash(url)}.html"
        return Document(
            text=page_html,
            metadata={ "page_hash": page_hash, "url": page_url, "title": page_title }
        )


    def query_webpage(self, url: str, query: str) -> str:
        """
        Retrieves a given webpage from a url and asks a question about the webpage.
        Returns a answer to the query

        Args:
            url (str): A url string of the webpage to query
            query (str): A question to ask about the webpage

        Returns:
            answer (str): A string with possible relevant answer to the query

        """

        page_hash = f"{get_hash(url)}.html"
        llm = OpenRouter(
            api_key=os.getenv('OPENROUTER_KEY'),
            max_tokens=1024,
            context_window=16384,
            temperature=0,
            model="openai/gpt-4.1"
        )
        filters = MetadataFilters(
            filters=[
                MetadataFilter(key="page_hash", operator=FilterOperator.EQ, value=page_hash)
            ]
        )
        query_engine = self.index.as_query_engine(
            llm=llm,
            similarity_top_k=5,
            response_mode="refine",
            filters=filters,
        )
        response = query_engine.query(query)
        if len(response.source_nodes) == 0:
            page_doc = self._get_webpage(url)
            documents = [page_doc]
            self.pipeline.run(documents=documents)
            response = query_engine.query(query)

        return str(response)


class SportStatsToolSpec(BaseToolSpec):
    """Sport Stats tool spec"""
    spec_functions = ["get_sport_stat"]

    def __init__(self):
        """Initailises SportStats tool spec"""
        self.leagues = ["mlb", "nhl", "wnba", "nba", "nfl"]
        self.driver = get_webdriver()
        self.vector_store = get_vector_store("sport-stats")
        self.pipeline = get_html_pipeline(self.vector_store)
        embed_model = OpenAIEmbedding(model=OpenAIEmbeddingModelType.TEXT_EMBED_3_SMALL, api_key=os.getenv("OPENAI_API_KEY"))
        self.index = VectorStoreIndex.from_vector_store(
            vector_store=self.vector_store, embed_model=embed_model
        )

    def _get_stat_document(self, url: str) -> Document:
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
        page_hash = f"{get_hash(url)}"
        return Document(
            text=page_html,
            metadata={ "page_hash": page_hash, "url": page_url, "title": page_title }
        )

    def get_sport_stat(self, league: str, query: str) -> str:
        """
        Answers questions related to player and team statistics of sports leagues

        Args:
            league (str): The sport league related to the query, must be either mlb, nhl, nfl, wnba or nba
            query (str): The question about the player, team and/or season

        Returns:
            str: The answer to the query
        """

        if league not in self.leagues:
            raise ValueError(f"Error: The league must be either mlb, nhl, wnba or nba. Gave {league}")

        url_query = query.replace(" ", "-")
        url = f"https://www.statmuse.com/{league}/ask/{url_query}"
        page_hash = f"{get_hash(url)}"
        llm = OpenRouter(
            api_key=os.getenv('OPENROUTER_KEY'),
            max_tokens=1024,
            context_window=16384,
            temperature=0,
            model="openai/gpt-4.1"
        )
        filters = MetadataFilters(
            filters=[
                MetadataFilter(key="page_hash", operator=FilterOperator.EQ, value=page_hash)
            ]
        )
        query_engine = self.index.as_query_engine(
            llm=llm,
            similarity_top_k=5,
            response_mode="compact",
            filters=filters,
        )
        response = query_engine.query(query)
        if len(response.source_nodes) == 0:
            stat_doc = self._get_stat_document(url)
            documents = [stat_doc]
            self.pipeline.run(documents=documents)
            response = query_engine.query(query)

        return str(response)



class ChessToolSpec(BaseToolSpec):
    """Chess tool spec"""

    spec_functions = ["image_to_fen", "uci_to_san", "get_best_move"]

    def __init__(self):
        """Initialises Chess tool spec"""


    def _get_image_uri(self, image_path: str) -> str:

        """
        Reads an image file and converts it to a data uri
        
        Args:
            image_path (str): The file path of the chessboard image

        Returns:
            uri (str): A string of the image uri
        
        """

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Error: Image not found at path: {image_path}")
        
        mime_type, _ = mimetypes.guess_type(image_path)

        if not mime_type or not mime_type.startswith('image/'):
            print(f"get_image_url: Warning: Could not detect the mimetype of image: {image_path}. Defaulting to image/jpeg")
            mime_type = 'image/jpeg' # Fallback

        with open(image_path, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode("utf-8")
            return f"data:{mime_type};base64,{encoded}"


    def image_to_fen(self, image_path: str, black_turn: bool) -> str:

        """
        Retrieves the fen notation from a chessboard image
        
        Args:
            image_path (str): The file path of the chessboard image
            black_turn (bool): If it is black turn to play. If it is black turn then set to True. If it is not then set to False

        Returns:
            fen_notation (str): A string of the FEN notation
        
        """

        def fix_fen_format(fen: str) -> str:
            return fen.replace("_", " ")

        try:
            
            image_uri = self._get_image_uri(image_path)
            
            payload = {
                "board_orientation": "predict",
                "cropped": False,
                "current_player": "black" if black_turn else "white",
                "image": image_uri,
                "predict_turn": True
            }

            response = requests.post(
                'http://app.chessvision.ai/predict',
                json=payload,
                timeout=30
            )
        
            result = response.json()

            if not result.get("success"):
                raise ValueError(f"Chessvision.ai returned a failed response: {result}")

            fen_string = result.get("result")

            if not fen_string:
                raise ValueError(f"Chessvision.ai failed to return a FEN string")
            else:
                return fix_fen_format(result["result"])

        except FileNotFoundError:
            raise
        except requests.RequestException as e:
            print(f"image_to_fen: Chessvision.ai API request failed: {e}")
            raise
        except (ValueError, KeyError) as e:
            print(f"image_to_fen Invalid API response: {e}")
            raise
        except Exception as e:
            print(f"image_to_fen: Unexpected error occured: {e}")
            raise


    def _get_chess_engine(self) -> str:

        """
        Helper function that retrieves the file path to the chess engine

        Args:

        Returns:
            path (str): The file path of the chess engine. Return None if no chess engine is installed

        """

        path = shutil.which("stockfish")
        return path if path else None
    

    def uci_to_san(self, fen: str, uci_move: str) -> str:

        """
        Convert a move given in UCI coordinate notation (e.g. 'e2e4', 'e7e8q')
        to Short Algebraic Notation (SAN) for the position described by `fen`

        Args:
            fen (str): A FEN string that includes the side‑to‑move field
            uci_move (str): Move in UCI notation as returned by Stockfish

        Returns:
            san_move (str): The move in SAN (e.g. 'Nf3+', 'exd8=Q#', 'O‑O')

        """

        board = chess.Board(fen)

        try:
            move = chess.Move.from_uci(uci_move)
        except ValueError as err:
            raise ValueError(f"Bad UCI move '{uci_move}': {err}")

        if move not in board.legal_moves:
            raise ValueError(f"Move {uci_move} is illegal in the given position")

        return board.san(move)


    def get_best_move(self, fen: str, san: bool = True) -> str:

        """
        Initialises the chess engine and gets the best move for the current player based on a given FEN string

        Args:
            fen (str): A FEN string containing the position of all pieces on the chess board
            san (bool): Specifies whether to return a SAN (Short Algebriac Notation) or UCI string of the best move to make

        Returns:
            uci or san move (str): Returns an UCI or SAN string of the best move to make based on the FEN string

        """

        engine_path = self._get_chess_engine()
        if not engine_path:
            raise FileNotFoundError("Error: Stockfish chess engine not installed")

        engine = Stockfish(path=engine_path)
        engine.set_fen_position(fen)
        best_move = engine.get_best_move()

        if not best_move:
            raise ValueError(f"Stockfish could not determine a best move for FEN: {fen}")
        
        try:
            if san:
                san_answer = self.uci_to_san(fen, best_move)
                return san_answer
            else:
                return best_move
        except Exception as e:
            print(e)
            raise ValueError("Error converting uci to san")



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
    chess = ChessToolSpec()

    local_funcs = {}

    calc_funcs = {
        name: getattr(calculator, name) for name in calculator.spec_functions
    }

    chess_funcs = {
        name: getattr(chess, name) for name in chess.spec_functions
    }

    local_funcs.update(calc_funcs)
    local_funcs.update(chess_funcs)

    code_executor = SimpleCodeExecutor(
        # give access to our functions defined above
        locals=local_funcs,
        globals={
            # give access to all builtins
            "__builtins__": __builtins__,
            # give access to numpy, pandas and chess
            "np": __import__("numpy"),
            "pd": __import__("pandas"),
            "chess": __import__("chess"),
            "chess.engine": __import__("chess.engine")
        },
    )

    return code_executor