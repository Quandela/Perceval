# MIT License
#
# Copyright (c) 2022 Quandela
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# As a special exception, the copyright holders of exqalibur library give you
# permission to combine exqalibur with code included in the standard release of
# Perceval under the MIT license (or modified versions of such code). You may
# copy and distribute such a combined system following the terms of the MIT
# license for both exqalibur and Perceval. This exception for the usage of
# exqalibur is limited to the python bindings used by Perceval.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import ast
import io
import operator
import re
import tokenize

import sympy as sp
from sympy.parsing.sympy_parser import factorial_notation


# Sympy functions that can be called from an expression string, and sympy constants that can appear in it
_EXPRESSION_FUNCTIONS = frozenset({
    "Abs", "Max", "Min", "acos", "acosh", "arg", "asin", "asinh", "atan", "atan2", "atanh", "binomial", "ceiling",
    "conjugate", "cos", "cosh", "exp", "factorial", "factorial2", "floor", "gamma", "im", "log", "loggamma", "re", "root", "sign",
    "sin", "sinh", "sqrt", "tan", "tanh"})
_EXPRESSION_CONSTANTS = frozenset({"pi", "E", "I", "oo", "zoo", "nan", "EulerGamma", "GoldenRatio", "Catalan"})
_BINARY_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                     ast.Div: operator.truediv, ast.Pow: operator.pow}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_LATEX_SYMBOL = re.compile(r"\\[A-Za-z][A-Za-z0-9_]*")
_MAX_EXPRESSION_LENGTH = 4096
_MAX_EXPRESSION_DEPTH = 256


def parse_expression(expression: str) -> sp.Expr:
    r"""Build a SymPy expression from arithmetic syntax, including symbols such as ``\phi``."""
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError("Expression is too long")

    source = expression.strip().replace("^", "**")
    latex_symbols = {}
    if "\\" in source:
        prefix = "_latex_"
        while prefix in source:
            prefix += "_"

        def replace_symbol(match: re.Match) -> str:
            name = f"{prefix}{len(latex_symbols)}"
            latex_symbols[name] = match[0]
            return f" {name} "

        source = _LATEX_SYMBOL.sub(replace_symbol, source).strip()

    try:
        if "!" in source:
            tokens = [(token.type, token.string) for token in tokenize.generate_tokens(io.StringIO(source).readline)]
            source = tokenize.untokenize(factorial_notation(tokens, {}, {})).strip()
        tree = ast.parse(source, mode="eval")
    except (SyntaxError, RecursionError, tokenize.TokenError) as err:
        raise ValueError(f"Syntax is not allowed in expression {expression!r}") from err

    def build(node: ast.expr, depth: int) -> sp.Expr:
        if depth > _MAX_EXPRESSION_DEPTH:
            raise ValueError("Expression is nested too deeply")
        if isinstance(node, ast.Constant):
            if type(node.value) is int:
                return sp.Integer(node.value)
            if type(node.value) in (float, complex):
                literal = ast.get_source_segment(source, node).replace("_", "")
                if type(node.value) is float:
                    return sp.Float(literal)
                coefficient = literal[:-1]
                number = sp.Integer(coefficient) if coefficient.isdecimal() else sp.Float(coefficient)
                return number * sp.I
        if isinstance(node, ast.Name):
            name = ast.get_source_segment(source, node)
            if name in latex_symbols:
                return sp.Symbol(latex_symbols[name])
            if name in _EXPRESSION_CONSTANTS:
                return getattr(sp, name)
            if not name.startswith("_") and not hasattr(sp, name):
                return sp.Symbol(name)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](build(node.operand, depth + 1))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            return _BINARY_OPERATORS[type(node.op)](build(node.left, depth + 1), build(node.right, depth + 1))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = ast.get_source_segment(source, node.func)
            if name in _EXPRESSION_FUNCTIONS:
                return getattr(sp, name)(*(build(arg, depth + 1) for arg in node.args))
        raise ValueError(f"Syntax is not allowed in expression {expression!r}")

    return build(tree.body, 0)
