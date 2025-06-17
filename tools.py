"""
    TODO:
    Tools to Create
    [x] Math Tool
    - YouTube Tool
    - Arxiv Search Tool :- https://llamahub.ai/l/readers/llama-index-readers-papers?from=
    
"""

from llama_index.core.tools.tool_spec.base import BaseToolSpec

class MathCalculatorToolSpec(BaseToolSpec):

    """Mathematical Calculator tool spec"""

    spec_functions = ["add", "subtract", "multiply", "divide", "modulos", "square_root", "exponent"]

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
    