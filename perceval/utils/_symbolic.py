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

import io
import keyword
import tokenize

import sympy as sp


# Sympy functions that can be called from an expression string, and sympy constants that can appear in it
_EXPRESSION_FUNCTIONS = frozenset({
    "Abs", "Max", "Min", "acos", "acosh", "arg", "asin", "asinh", "atan", "atan2", "atanh", "binomial", "ceiling",
    "conjugate", "cos", "cosh", "exp", "factorial", "floor", "gamma", "im", "log", "loggamma", "re", "root", "sign",
    "sin", "sinh", "sqrt", "tan", "tanh"})
_EXPRESSION_CONSTANTS = frozenset({"pi", "E", "I", "oo", "zoo", "nan", "EulerGamma", "GoldenRatio", "Catalan"})
# Operators allowed in an expression string
_EXPRESSION_OPERATORS = frozenset({"+", "-", "*", "/", "^", "**", "(", ")", ",", "!"})  # ".", "[", "{" not included


def parse_expression(expression: str) -> sp.Expr:
    """Parse an expression string that may come from an untrusted source (serialized circuit file, remote platform)

    `sympy.S` evaluates the string as Python code. The string is therefore first checked to be a plain arithmetic
    expression: numbers, symbols, the operators of `_EXPRESSION_OPERATORS`, and calls to the sympy functions of
    `_EXPRESSION_FUNCTIONS` or to undefined functions (a symbol applied to arguments). Anything else, in particular
    attribute access, subscripts, string literals and keyword arguments, is refused.

    :param expression: the expression to parse
    :return: the sympy expression
    :raise ValueError: if the string is not a plain arithmetic expression
    """
    expression = expression.strip()
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(expression).readline))
    except (tokenize.TokenError, SyntaxError) as err:
        raise ValueError(f"invalid expression {expression!r}: {err}") from err
    for i, tok in enumerate(tokens):
        tok_type, tok_string = tok.type, tok.string
        if tok_type == tokenize.ENDMARKER or (tok_type in (tokenize.NEWLINE, tokenize.NL) and tok_string == ""):
            continue
        if tok_type == tokenize.NAME:
            next_tok = tokens[i + 1] if i + 1 < len(tokens) else None
            is_call = next_tok is not None and next_tok.type == tokenize.OP and next_tok.string == "("
            if is_call:
                if tok_string not in _EXPRESSION_FUNCTIONS:
                    raise ValueError(f"{tok_string!r} function is not allowed in expression {expression!r}")

            else:
                # We don't want to reject variable names, so we also check that it's not a sympy reserved name
                if tok_string.startswith("_") or keyword.iskeyword(tok_string) or \
                        tok_string not in _EXPRESSION_CONSTANTS and hasattr(sp, tok_string):
                    raise ValueError(f"{tok_string!r} is not allowed in expression {expression!r}")

        elif tok_type == tokenize.OP:
            if tok_string not in _EXPRESSION_OPERATORS:
                raise ValueError(f"operator {tok_string!r} is not allowed in expression {expression!r}")
        elif tok_type != tokenize.NUMBER:
            raise ValueError(f"invalid expression {expression!r}")
    return sp.S(expression)
