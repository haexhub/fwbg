"""Python source for the ``inline-tests`` rule of ``check.py``.

Delivered by the ``com.github.haexmas.atoms.code-checks`` molecule next to
``check.py``; do not edit this copy, the next ``spaex install`` overwrites it.
"""

from __future__ import annotations

import re

# Comments and string literals: test code quoted in one is not test code.
_PY_NOT_CODE = re.compile(
    rb'''#[^\n]*|"""[^"\\]*(?:(?:\\[\s\S]|"(?!""))[^"\\]*)*"""'''
    rb"""|'''[^'\\]*(?:(?:\\[\s\S]|'(?!''))[^'\\]*)*'''"""
    rb'''|"[^"\\\n]*(?:\\[\s\S][^"\\\n]*)*"'''
    rb"""|'[^'\\\n]*(?:\\[\s\S][^'\\\n]*)*'"""
)


def blank_literals(data: bytes) -> bytes:
    """``data`` without comment and literal contents; every newline stays in place."""
    return _PY_NOT_CODE.sub(lambda match: re.sub(rb"[^\n]", b" ", match[0]), data)
