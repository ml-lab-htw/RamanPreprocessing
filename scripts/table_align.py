"""Decimal-aligned table cells for the paper's generated tables.

A value with an interval subscript, such as ``$-10.7_{[-17.6,\\,-3.5]}$``, cannot be aligned in one
``l`` or ``r`` column: the integer parts differ in width and the subscripts in length. Each such
cell is therefore written as three columns, ``ALIGN``: the sign and integer part (right-aligned),
the decimal part (left-aligned against it, no gap), and the subscript (left-aligned after a thin
space). A header over the cell spans the three columns (``span``).
"""
from __future__ import annotations

ALIGN = r"r@{}l@{\,}l"
EMPTY = " & "   # the three empty cells of a row without a value


def aligned(value: str, sub: str = "", gray: bool = False, bold: bool = False) -> str:
    """Three ``&``-separated cells for ``value`` (e.g. ``-10.7``, ``+3``, ``0``) with the math subscript
    ``sub`` (without ``_``), gray or with a bold value if asked."""
    whole, _, dec = value.partition(".")

    def cell(m: str) -> str:
        if not m:
            return ""
        m = f"${m}$"
        return rf"\textcolor{{gray}}{{{m}}}" if gray else m

    def b(x: str) -> str:
        return rf"\mathbf{{{x}}}" if bold and x else x
    return " & ".join([cell(b(whole)), cell(b("." + dec if dec else "")), cell(f"{{}}_{{{sub}}}" if sub else "")])


def span(text: str, align: str = "c") -> str:
    """A header cell over the three columns of an aligned value."""
    return rf"\multicolumn{{3}}{{{align}}}{{{text}}}"
