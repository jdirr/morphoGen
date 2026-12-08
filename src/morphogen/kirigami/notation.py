"""The line notation of kirigami: a pattern of cuts in a sheet, written as one short string.

The notation is that of Hanakata (2026, arXiv:2612.00034, *KiriSMILES*), after the line
notations of chemistry. A string describes only what is cut: the size of the sheet, its
thickness, its material and its loading are the context of the string, not part of it,
and the unit of length is that of the context (millimetres throughout morphoGen). The
sheet is the rectangle ``[0, L] x [0, W]``, clamped at its ends ``x = 0`` and ``x = L``
and pulled along ``x``; its edges ``y = 0`` (b, bottom) and ``y = W`` (t, top) are free.

A string takes one of two forms (spaces are ignored):

* the **free form** places pieces in the sheet, joined by semicolons, ``x`` measured from
  the middle of the sheet and ``y`` from its centre line, or from a free edge (``b+2.9``:
  2.9 above the bottom edge; ``t-3.5``: 3.5 below the top edge; ``b``, ``t``: the edges);
* the **lattice form**, which starts with ``P``, repeats a motif of pieces on a lattice:
  ``P<px>x<py>S<s>O<o>[motif]N<n>E<e>`` places the lattice points at
  ``x = x0 + i px``, ``y = W/2 + o + (i s + j) py`` for the columns ``i = 0 ... n-1``
  (``x0 = (L - (n - 1) px) / 2``: a band of columns centred in the sheet, solid pads at the
  clamped ends) and every row ``j`` that reaches the sheet; the slits written at the top
  of the motif are placed in fractions of the cell (``V12@0,1/2``) and kept only if they
  lie within the band, any other piece in mm from the lattice point (copied whole); every
  cut that crosses a free edge is clipped there (an edge crack), and every cut piece
  shorter than the trim ``e`` dropped.

The pieces:

========================  ==================================================================
``V80@x,y``               a straight slit of length 80 centred at ``(x, y)``, across the
                          pull (along ``y``); ``H``: along the pull; ``D``, ``A``: at 45 and
                          135 degrees; ``R30:24@x,y``: at any whole angle (here 30 degrees)
``C(x,y;x,y;...)``        a cut along the polyline through the points
``K15@x``, ``K15@xt``     a crack running 15 in from the bottom (or top) edge at ``x``
``X(x,y;...)``            a hole: the polygon is removed
``+(x,y;...)``            a solid: the polygon is added back after the holes
``+E(a,b,deg)@x,y``       an ellipse of semi-axes ``a`` and ``b`` turned by ``deg``, added
                          back (at the centre if ``@x,y`` is omitted)
``+B(p0;p1;p2;p3)w<w>``   a strip of width ``w`` along the cubic Bezier curve of the four
                          control points, added back
``k<w>`` after a cut      a kerf: each straight segment becomes a slot of width ``w`` with
                          square ends (a slot that starts at a free edge starts 1 mm
                          outside it); after a group, every cut inside without its own
``(...){op}...``          a group, which stands wherever a piece can, with operations
                          applied from left to right about the origin of its frame:
                          ``{mx}`` (x -> -x), ``{my}`` (y -> -y), ``{i}`` (inversion), each
                          keeping the pieces and adding their images, and ``{t<p>x<n>}``,
                          ``n`` copies ``p`` apart along ``x``, centred on the original
========================  ==================================================================

The grammar (extended Backus-Naur form; braces: repetition, brackets: an option)::

    string    = lattice | freeform
    freeform  = item { ";" item }
    item      = group | slit | cut | crack | hole | solid | ellipse | strip
    group     = "(" freeform ")" { op } [ kerf ]
    op        = "{mx}" | "{my}" | "{i}" | "{t" number "x" integer "}"
    slit      = dir number "@" number "," y [ kerf ]
    dir       = "H" | "V" | "D" | "A" | "R" integer ":"
    cut       = "C" points [ kerf ]
    crack     = "K" number "@" number [ "b" | "t" ] [ kerf ]
    hole      = "X" points
    solid     = "+" points
    ellipse   = "+E(" number "," number "," number ")" [ "@" number "," y ]
    strip     = "+B" points "w" number                  (four points)
    points    = "(" number "," y { ";" number "," y } ")"
    y         = number | ( "b" | "t" ) [ ( "+" | "-" ) number ]
    kerf      = "k" number
    lattice   = "P" number "x" number "S" fraction "O" number
                "[" motifitem { ";" motifitem } "]" "N" integer "E" number
    motifitem = dir number "@" fraction "," fraction | item   (no cracks, no b/t)
    fraction  = integer [ "/" integer ]
    number    = [ "+" | "-" ] digits [ "." digits ]

The numbers of the lattice header are unsigned; lengths, kerfs, widths and cell sizes are
positive; the denominators of fractions are at most 24.

Two levels of identity (:func:`canonical`, :func:`geometry_key`): the canonical string
rounds the numbers to 1 um, reduces the fractions and sorts and deduplicates the pieces of
every group, so that printing it again returns it; the geometry key is a hash of the cut
geometry itself on an ``L x W`` sheet (coordinates rounded to 0.01 mm), the same however
the design is written (order of the pieces and of the points of a polygon, symmetry
operations, free or lattice form, extra points along a straight cut) and under the two
mirror symmetries of the sheet. The key is morphoGen's own hash: equal for equal designs
here, but not the digits of other implementations of the notation.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

#: The angles (degrees from the pull, counterclockwise) of the letters of the slits
DIRECTIONS = {"H": 0, "V": 90, "D": 45, "A": 135}
#: The largest denominator of a fraction of the lattice
MAX_DENOMINATOR = 24
#: How far beyond a free edge a slot that starts there begins (mm)
OVERCUT = 1.0
#: The precision of the canonical string (mm) and of the geometry key (mm)
CANONICAL_PRECISION = 1e-3
KEY_PRECISION = 1e-2
#: The chord tolerance of the outlines of ellipses and Bezier strips (mm)
OUTLINE_TOLERANCE = 1e-2
#: The deepest nesting of groups
MAX_DEPTH = 64
#: Coordinates closer than this (mm) are the same: pieces that are their own images, points
#: on a free edge, slits within the band of columns
_TOL = 1e-6


class NotationError(ValueError):
    """A string that is not written in the notation, with where it goes wrong: ``position``
    (the index of the faulty character in the string as given) and the message."""

    def __init__(self, message: str, text: str = "", position: int | None = None):
        self.message = message
        self.text = text
        self.position = position
        if position is not None and text:
            before = text[max(0, position - 24) : position]
            after = text[position : position + 24]
            message = f"{message} (character {position + 1}: '{before}' ^ '{after}')"
        super().__init__(message)


# -- the parsed string ------------------------------------------------------------------------

#: A ``y`` coordinate: the edge it is measured from ("" for the centre line, "b", "t") and
#: the offset from it
YCoord = tuple[str, float]
#: A point of the free form: ``x`` and ``y``
Point = tuple[float, YCoord]


@dataclass(frozen=True)
class Slit:
    """A straight slit: its direction letter (``H``, ``V``, ``D``, ``A`` or ``R``), its
    angle (degrees), length, centre and kerf (None: inherited)."""

    letter: str
    angle: int
    length: float
    x: float
    y: YCoord
    kerf: float | None = None


@dataclass(frozen=True)
class CellSlit:
    """A slit at the top of a motif, placed in fractions ``u`` of ``px`` and ``v`` of
    ``py`` from the lattice point."""

    letter: str
    angle: int
    length: float
    u: Fraction
    v: Fraction


@dataclass(frozen=True)
class PolyCut:
    """A cut along a polyline (two points or more)."""

    points: tuple[Point, ...]
    kerf: float | None = None


@dataclass(frozen=True)
class Crack:
    """A crack running ``length`` in from the bottom (``edge`` "b") or top ("t") edge at
    ``x``."""

    length: float
    x: float
    edge: str = "b"
    kerf: float | None = None


@dataclass(frozen=True)
class HoleItem:
    """A hole: the polygon removed."""

    points: tuple[Point, ...]


@dataclass(frozen=True)
class SolidItem:
    """A solid: the polygon added back after the holes."""

    points: tuple[Point, ...]


@dataclass(frozen=True)
class EllipseItem:
    """An ellipse of semi-axes ``a`` and ``b`` turned by ``angle`` (degrees), centred at
    ``at`` (None: the origin of the frame), added back."""

    a: float
    b: float
    angle: float
    at: Point | None = None


@dataclass(frozen=True)
class StripItem:
    """A strip of width ``width`` along the cubic Bezier curve of four control points,
    added back."""

    points: tuple[Point, ...]
    width: float


@dataclass(frozen=True)
class Group:
    """Items with their operations (``("mx",)``, ``("my",)``, ``("i",)``,
    ``("t", p, n)``), applied from left to right, and a kerf for the cuts within."""

    items: tuple
    ops: tuple = ()
    kerf: float | None = None


@dataclass(frozen=True)
class Lattice:
    """The lattice form: the cell ``px x py``, the column shift ``s``, the offset ``o``,
    the motif, the number of columns ``n`` and the edge trim ``e``."""

    px: float
    py: float
    s: Fraction
    o: float
    motif: tuple
    n: int
    e: float


# -- the parser --------------------------------------------------------------------------------


class _Parser:
    """Recursive descent over the string without its spaces (positions are mapped back to
    the string as given)."""

    def __init__(self, text: str):
        self.text = text
        kept = [(i, c) for i, c in enumerate(text) if not c.isspace()]
        self.where = [i for i, _ in kept]
        self.s = "".join(c for _, c in kept)
        self.i = 0

    # -- reading ---------------------------------------------------------------------------

    def error(self, message: str, at: int | None = None) -> NotationError:
        at = self.i if at is None else at
        pos = self.where[at] if at < len(self.where) else len(self.text)
        return NotationError(message, self.text, pos)

    def peek(self, k: int = 0) -> str:
        j = self.i + k
        return self.s[j] if j < len(self.s) else ""

    def eat(self, token: str) -> bool:
        if self.s.startswith(token, self.i):
            self.i += len(token)
            return True
        return False

    def expect(self, token: str, what: str) -> None:
        if not self.eat(token):
            found = f"'{self.peek()}'" if self.peek() else "the end of the string"
            raise self.error(f"expected '{token}' {what}, found {found}")

    def digits(self) -> str:
        start = self.i
        while self.peek().isdigit():
            self.i += 1
        return self.s[start : self.i]

    def number(self, what: str, signed: bool = True) -> float:
        start = self.i
        sign = 1.0
        if self.peek() in ("+", "-"):
            if not signed:
                raise self.error(f"{what} is unsigned")
            sign = -1.0 if self.peek() == "-" else 1.0
            self.i += 1
        whole = self.digits()
        if not whole:
            raise self.error(f"expected a number ({what})", start)
        text = whole
        if self.peek() == "." and self.peek(1).isdigit():
            self.i += 1
            text += "." + self.digits()
        return sign * float(text)

    def positive(self, what: str, signed: bool = True) -> float:
        start = self.i
        value = self.number(what, signed)
        if not value > 0.0:
            raise self.error(f"{what} must be positive", start)
        return value

    def integer(self, what: str) -> int:
        start = self.i
        text = self.digits()
        if not text:
            raise self.error(f"expected a whole number ({what})", start)
        return int(text)

    def fraction(self, what: str) -> Fraction | None:
        """A fraction of the lattice, or None (nothing consumed) where there is none."""
        start = self.i
        num = self.digits()
        if not num:
            return None
        if self.peek() == "." or (self.peek() == "/" and not self.peek(1).isdigit()):
            self.i = start
            return None
        den = 1
        if self.eat("/"):
            den = int(self.digits())
            if not 0 < den <= MAX_DENOMINATOR:
                raise self.error(f"the denominator of {what} must be 1 to {MAX_DENOMINATOR}", start)
        return Fraction(int(num), den)

    # -- the grammar -----------------------------------------------------------------------

    def parse(self):
        if not self.s:
            raise NotationError("an empty string has no pieces", self.text, 0)
        if self.peek() == "P":
            result = self.lattice()
        else:
            result = self.freeform(motif=False, depth=0)
        if self.i < len(self.s):
            raise self.error(f"unexpected '{self.peek()}' after a complete string")
        return result

    def freeform(self, motif: bool, depth: int) -> tuple:
        items = [self.item(motif, depth)]
        while self.eat(";"):
            items.append(self.item(motif, depth))
        return tuple(items)

    def item(self, motif: bool, depth: int):
        c = self.peek()
        if c == "(":
            return self.group(motif, depth)
        if c in DIRECTIONS or c == "R":
            letter, angle = self.direction()
            length = self.positive("the length of a slit")
            self.expect("@", "before the centre of a slit")
            x = self.number("the x of a slit")
            self.expect(",", "between the x and y of a slit")
            y = self.ycoord(motif)
            return Slit(letter, angle, length, x, y, self.kerf())
        if c == "C":
            self.i += 1
            points = self.points(motif, "a cut")
            if len(points) < 2:
                raise self.error("a cut needs two points or more")
            return PolyCut(points, self.kerf())
        if c == "K":
            if motif:
                raise self.error(
                    "a motif cannot hold a crack (a lattice point does not know where the "
                    "edges are)"
                )
            self.i += 1
            length = self.positive("the length of a crack")
            self.expect("@", "before the x of a crack")
            x = self.number("the x of a crack")
            edge = "b"
            if self.peek() in ("b", "t"):
                edge = self.peek()
                self.i += 1
            return Crack(length, x, edge, self.kerf())
        if c == "X":
            self.i += 1
            points = self.points(motif, "a hole")
            if len(points) < 3:
                raise self.error("a hole needs three points or more")
            return HoleItem(points)
        if c == "+":
            if self.eat("+E("):
                a = self.positive("a semi-axis of an ellipse")
                self.expect(",", "between the semi-axes of an ellipse")
                b = self.positive("a semi-axis of an ellipse")
                self.expect(",", "before the angle of an ellipse")
                angle = self.number("the angle of an ellipse")
                self.expect(")", "after the angle of an ellipse")
                at = None
                if self.eat("@"):
                    x = self.number("the x of an ellipse")
                    self.expect(",", "between the x and y of an ellipse")
                    at = (x, self.ycoord(motif))
                return EllipseItem(a, b, angle, at)
            if self.eat("+B"):
                points = self.points(motif, "a strip")
                if len(points) != 4:
                    raise self.error("a strip is a cubic Bezier curve: four control points")
                self.expect("w", "before the width of a strip")
                return StripItem(points, self.positive("the width of a strip"))
            self.i += 1
            points = self.points(motif, "a solid")
            if len(points) < 3:
                raise self.error("a solid needs three points or more")
            return SolidItem(points)
        found = f"'{c}'" if c else "the end of the string"
        raise self.error(
            "expected a piece (a slit H V D A R, a cut C, a crack K, a hole X, a solid +, "
            f"or a group in parentheses), found {found}"
        )

    def direction(self) -> tuple[str, int]:
        c = self.peek()
        self.i += 1
        if c != "R":
            return c, DIRECTIONS[c]
        angle = self.integer("the angle of a slit in whole degrees")
        self.expect(":", "after the angle of a slit")
        return "R", angle

    def ycoord(self, motif: bool) -> YCoord:
        c = self.peek()
        if c in ("b", "t"):
            if motif:
                raise self.error(
                    "a motif cannot measure y from an edge (a lattice point does not know "
                    "where the edges are)"
                )
            self.i += 1
            if self.peek() in ("+", "-"):
                sign = -1.0 if self.peek() == "-" else 1.0
                self.i += 1
                return c, sign * self.number("the offset from an edge", signed=False)
            return c, 0.0
        return "", self.number("a y coordinate")

    def points(self, motif: bool, what: str) -> tuple[Point, ...]:
        self.expect("(", f"before the points of {what}")
        points = []
        while True:
            x = self.number(f"the x of a point of {what}")
            self.expect(",", f"between the x and y of a point of {what}")
            points.append((x, self.ycoord(motif)))
            if not self.eat(";"):
                break
        self.expect(")", f"after the points of {what}")
        return tuple(points)

    def kerf(self) -> float | None:
        if self.eat("k"):
            return self.positive("a kerf")
        return None

    def group(self, motif: bool, depth: int) -> Group:
        if depth >= MAX_DEPTH:
            raise self.error(f"groups are nested deeper than {MAX_DEPTH}")
        self.expect("(", "before a group")
        items = self.freeform(motif, depth + 1)
        self.expect(")", "at the end of a group")
        ops = []
        while self.peek() == "{":
            start = self.i
            if self.eat("{mx}"):
                ops.append(("mx",))
            elif self.eat("{my}"):
                ops.append(("my",))
            elif self.eat("{i}"):
                ops.append(("i",))
            elif self.eat("{t"):
                p = self.number("the spacing of a repetition")
                self.expect("x", "between the spacing and the count of a repetition")
                n = self.integer("the count of a repetition")
                if n < 1:
                    raise self.error("a repetition makes one copy or more", start)
                self.expect("}", "after a repetition")
                ops.append(("t", p, n))
            else:
                raise self.error("expected an operation: {mx}, {my}, {i} or {t<p>x<n>}")
        return Group(items, tuple(ops), self.kerf())

    def lattice(self) -> Lattice:
        self.expect("P", "at the start of a lattice")
        px = self.positive("the cell size px", signed=False)
        self.expect("x", "between the cell sizes")
        py = self.positive("the cell size py", signed=False)
        self.expect("S", "before the column shift")
        if self.peek() in ("+", "-"):
            raise self.error("the column shift is unsigned")
        s = self.fraction("the column shift")
        if s is None:
            raise self.error("expected the column shift as a fraction, such as 1/2")
        self.expect("O", "before the offset")
        o = self.number("the offset of the lattice", signed=False)
        self.expect("[", "before the motif")
        motif = [self.motif_item()]
        while self.eat(";"):
            motif.append(self.motif_item())
        self.expect("]", "after the motif")
        self.expect("N", "before the number of columns")
        start = self.i
        n = self.integer("the number of columns")
        if n < 1:
            raise self.error("a lattice has one column or more", start)
        self.expect("E", "before the edge trim")
        e = self.number("the edge trim", signed=False)
        return Lattice(px, py, s, o, tuple(motif), n, e)

    def motif_item(self):
        if self.peek() in DIRECTIONS or self.peek() == "R":
            letter, angle = self.direction()
            length = self.positive("the length of a slit")
            self.expect("@", "before the position of a slit")
            u = self.fraction("a position in the cell")
            if u is None or not self.eat(","):
                raise self.error(
                    "a slit of a motif is placed in fractions of the cell (such as 0,1/2); "
                    "to place it in mm, put it in a group: (V12@0.5,0)"
                )
            v = self.fraction("a position in the cell")
            if v is None:
                raise self.error(
                    "a slit of a motif is placed in fractions of the cell (such as 0,1/2); "
                    "to place it in mm, put it in a group: (V12@0.5,0)"
                )
            if self.peek() == "k":
                raise self.error(
                    "a slit of a motif has no kerf of its own: put it in a group with "
                    "the kerf, (V12@0,0)k0.5"
                )
            return CellSlit(letter, angle, length, u, v)
        return self.item(motif=True, depth=0)


# -- the canonical string -----------------------------------------------------------------------


def _num(value: float) -> str:
    """A number rounded to 1 um, without trailing zeros."""
    q = int(_quantized([value], CANONICAL_PRECISION)[0])
    if q == 0:
        return "0"
    whole, frac = divmod(abs(q), round(1 / CANONICAL_PRECISION))
    text = str(whole) + (f".{frac:03d}".rstrip("0") if frac else "")
    return ("-" if q < 0 else "") + text


def _frac(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else str(value)


def _y(y: YCoord) -> str:
    edge, off = y
    if not edge:
        return _num(off)
    text = _num(off)
    if text == "0":
        return edge
    return edge + (text if text.startswith("-") else "+" + text)


def _pts(points) -> str:
    return "(" + ";".join(f"{_num(x)},{_y(y)}" for x, y in points) + ")"


def _kerf(kerf: float | None) -> str:
    return "" if kerf is None else "k" + _num(kerf)


def _dir(letter: str, angle: int) -> str:
    return f"R{angle}:" if letter == "R" else letter


def _item(item) -> str:
    if isinstance(item, Slit):
        head = _dir(item.letter, item.angle) + _num(item.length)
        return f"{head}@{_num(item.x)},{_y(item.y)}{_kerf(item.kerf)}"
    if isinstance(item, CellSlit):
        head = _dir(item.letter, item.angle) + _num(item.length)
        return f"{head}@{_frac(item.u)},{_frac(item.v)}"
    if isinstance(item, PolyCut):
        return "C" + _pts(item.points) + _kerf(item.kerf)
    if isinstance(item, Crack):
        edge = "t" if item.edge == "t" else ""
        return f"K{_num(item.length)}@{_num(item.x)}{edge}{_kerf(item.kerf)}"
    if isinstance(item, HoleItem):
        return "X" + _pts(item.points)
    if isinstance(item, SolidItem):
        return "+" + _pts(item.points)
    if isinstance(item, EllipseItem):
        text = f"+E({_num(item.a)},{_num(item.b)},{_num(item.angle)})"
        if item.at is not None and not (_num(item.at[0]) == "0" and _y(item.at[1]) == "0"):
            text += f"@{_num(item.at[0])},{_y(item.at[1])}"
        return text
    if isinstance(item, StripItem):
        return "+B" + _pts(item.points) + "w" + _num(item.width)
    if isinstance(item, Group):
        ops = ""
        for op in item.ops:
            ops += (
                "{t" + _num(op[1]) + "x" + str(op[2]) + "}" if op[0] == "t" else "{" + op[0] + "}"
            )
        return "(" + _items(item.items) + ")" + ops + _kerf(item.kerf)
    raise TypeError(f"not an item of the notation: {item!r}")


def _items(items) -> str:
    """The items of a list, each canonical, sorted and without repeats."""
    return ";".join(sorted({_item(item) for item in items}))


def _print(result) -> str:
    if isinstance(result, Lattice):
        return (
            f"P{_num(result.px)}x{_num(result.py)}S{_frac(result.s)}O{_num(result.o)}"
            f"[{_items(result.motif)}]N{result.n}E{_num(result.e)}"
        )
    return _items(result)


# -- the pieces of a pattern ------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Cut:
    """A cut of a pattern: a polyline (``k x 2``, mm, in the frame of the sheet) and the
    width of its slot (``kerf``; 0: a cut of zero width). ``kind``: how it was written
    ("slit", "polyline" or "crack")."""

    points: np.ndarray
    kerf: float = 0.0
    kind: str = "polyline"

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())

    @property
    def slot(self) -> bool:
        return self.kerf > 0.0


@dataclass(frozen=True, eq=False)
class Hole:
    """A hole of a pattern: the polygon removed (``k x 2``, mm)."""

    points: np.ndarray


@dataclass(frozen=True, eq=False)
class Solid:
    """A solid of a pattern, added back after the holes: its outline (``k x 2``, mm), its
    shape ("polygon", "ellipse" or "strip") and, for an ellipse, ``(cx, cy, a, b, angle)``,
    for a strip, its four control points (flattened) and its width."""

    points: np.ndarray
    shape: str = "polygon"
    params: tuple = ()


def _segment_ends(center, length: float, angle: float) -> np.ndarray:
    t = np.radians(angle)
    half = 0.5 * length * np.array([math.cos(t), math.sin(t)])
    # cos(90 degrees) is 6e-17, not 0: the slits along the axes are exactly along them
    half[np.abs(half) < 1e-12 * max(length, 1.0)] = 0.0
    return np.array([center - half, center + half])


def ellipse_outline(cx, cy, a, b, angle, tolerance: float = OUTLINE_TOLERANCE) -> np.ndarray:
    """The polygon of an ellipse, its chords within ``tolerance`` of the curve (a multiple
    of four sides, symmetric about the axes)."""
    r = max(a, b)
    step = 2.0 * math.acos(max(-1.0, 1.0 - tolerance / r)) if tolerance < r else math.pi / 2
    n = max(24, 4 * math.ceil(2.0 * math.pi / step / 4.0))
    t = 2.0 * np.pi * np.arange(n) / n
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    x, y = a * np.cos(t), b * np.sin(t)
    return np.column_stack([cx + c * x - s * y, cy + s * x + c * y])


def bezier(control: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points and tangents of the cubic Bezier curve of four control points."""
    p0, p1, p2, p3 = np.asarray(control, dtype=float)
    t = np.asarray(t, dtype=float)[:, None]
    u = 1.0 - t
    point = u**3 * p0 + 3 * u**2 * t * p1 + 3 * u * t**2 * p2 + t**3 * p3
    tangent = 3 * u**2 * (p1 - p0) + 6 * u * t * (p2 - p1) + 3 * t**2 * (p3 - p2)
    return point, tangent


def strip_outline(control, width: float, tolerance: float = OUTLINE_TOLERANCE) -> np.ndarray:
    """The polygon of a strip of ``width`` along a cubic Bezier curve: its two sides
    offset by half the width, flat at both ends."""
    control = np.asarray(control, dtype=float).reshape(4, 2)
    p0, p1, p2, p3 = control
    curvature = 6.0 * max(np.linalg.norm(p0 - 2 * p1 + p2), np.linalg.norm(p1 - 2 * p2 + p3))
    spread = np.linalg.norm(np.diff(control, axis=0), axis=1).sum()
    n = math.ceil(math.sqrt(curvature / (8.0 * tolerance))) if curvature > 0 else 1
    n = int(min(max(n, math.ceil(spread / 2.0), 8), 2048))
    point, tangent = bezier(control, np.linspace(0.0, 1.0, n + 1))
    norm = np.linalg.norm(tangent, axis=1)
    if norm[0] < _TOL:  # a control point on an end: the direction to the next one
        tangent[0] = (p2 if np.linalg.norm(p2 - p0) > _TOL else p3) - p0
    if norm[-1] < _TOL:
        tangent[-1] = p3 - (p1 if np.linalg.norm(p3 - p1) > _TOL else p0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-300)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]]) * (0.5 * width)
    return np.vstack([point + normal, (point - normal)[::-1]])


def _mapped(piece, sx: float, sy: float, dx: float, dy: float):
    """The image of a piece by ``(x, y) -> (sx x + dx, sy y + dy)``, ``sx, sy = +-1``."""
    scale, shift = np.array([sx, sy]), np.array([dx, dy])
    points = piece.points * scale + shift if len(piece.points) else piece.points
    if isinstance(piece, Cut):
        return Cut(points, piece.kerf, piece.kind)
    if isinstance(piece, Hole):
        return Hole(points)
    if piece.shape == "ellipse":
        cx, cy, a, b, angle = piece.params
        angle = angle if sx * sy > 0 else -angle
        return Solid(points, "ellipse", (sx * cx + dx, sy * cy + dy, a, b, angle % 180.0))
    if piece.shape == "strip":
        control = np.asarray(piece.params[:8]).reshape(4, 2) * scale + shift
        return Solid(points, "strip", (*control.ravel(), piece.params[8]))
    return Solid(points, piece.shape, piece.params)


# -- canonical forms of the pieces (deduplication and the geometry key) -------------------------


def _nanometres(values) -> np.ndarray:
    """Values (mm) in whole nanometres: the round-off of their arithmetic left out."""
    return np.rint(np.asarray(values, dtype=float) * 1e6).astype(np.int64)


def _quantized(values, quantum: float) -> np.ndarray:
    """Integers of ``values / quantum``, rounded half away from zero in whole nanometres
    (symmetric, the mirror image of a rounded value is the rounded mirror image, and the
    same for values that differ by their round-off only)."""
    n = _nanometres(values)
    q = max(round(quantum * 1e6), 1)
    return np.sign(n) * ((np.abs(n) + q // 2) // q)


def _rounded(values, quantum: float) -> tuple[int, ...]:
    return tuple(int(i) for i in _quantized(values, quantum).ravel())


def _simplified(points: np.ndarray, closed: bool, tol: float) -> np.ndarray:
    """A polyline or polygon without repeated points and without points along straight
    stretches (closer than ``tol`` to the segment of their neighbours, between them)."""
    pts = [p for i, p in enumerate(points) if i == 0 or np.linalg.norm(p - points[i - 1]) > tol]
    if closed and len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) <= tol:
        pts.pop()
    changed = True
    while changed and len(pts) > (3 if closed else 2):
        changed = False
        n = len(pts)
        for i in range(n if closed else n - 2):
            a, b, c = pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
            ac = c - a
            ll = float(ac @ ac)
            if ll <= tol * tol:
                continue
            t = float((b - a) @ ac) / ll
            if (
                0.0 < t < 1.0
                and abs(ac[0] * (b - a)[1] - ac[1] * (b - a)[0]) / math.sqrt(ll) <= tol
            ):
                del pts[(i + 1) % n]
                changed = True
                break
    return np.array(pts)


def _open_key(points: np.ndarray, quantum: float) -> tuple:
    forward = _rounded(points, quantum)
    backward = _rounded(points[::-1], quantum)
    return min(forward, backward)


def _cyclic_key(points: np.ndarray, quantum: float) -> tuple:
    best = None
    for seq in (points, points[::-1]):
        q = [_rounded(p, quantum) for p in seq]
        for k in range(len(q)):
            cand = tuple(c for p in q[k:] + q[:k] for c in p)
            if best is None or cand < best:
                best = cand
    return best


def piece_key(piece, quantum: float = _TOL, simplify: bool = False) -> tuple:
    """A canonical tuple of a piece (equal for equal pieces, whatever the order or the
    direction of their points), its coordinates rounded to ``quantum``; ``simplify``: the
    extra points along straight stretches left out."""
    if isinstance(piece, Cut):
        pts = _simplified(piece.points, False, 1e-6) if simplify else piece.points
        return ("C", _rounded([piece.kerf], quantum)[0], _open_key(pts, quantum))
    if isinstance(piece, Hole):
        pts = _simplified(piece.points, True, 1e-6) if simplify else piece.points
        return ("X", _cyclic_key(pts, quantum))
    if piece.shape == "ellipse":
        cx, cy, a, b, angle = piece.params
        if a < b:
            a, b, angle = b, a, angle + 90.0
        angle = round(angle % 180.0, 6) % 180.0
        if _rounded([a], quantum) == _rounded([b], quantum):
            angle = 0.0
        return ("E", _rounded([cx, cy, a, b], quantum), _rounded([angle], quantum))
    if piece.shape == "strip":
        control = np.asarray(piece.params[:8]).reshape(4, 2)
        return ("B", _rounded([piece.params[8]], quantum), _open_key(control, quantum))
    pts = _simplified(piece.points, True, 1e-6) if simplify else piece.points
    return ("S", _cyclic_key(pts, quantum))


def _unique(pieces: Iterable) -> list:
    seen, out = set(), []
    for piece in pieces:
        k = piece_key(piece)
        if k not in seen:
            seen.add(k)
            out.append(piece)
    return out


# -- expansion onto a sheet ------------------------------------------------------------------


def _ycoord(y: YCoord, width: float) -> float:
    edge, off = y
    return off + (-0.5 * width if edge == "b" else 0.5 * width if edge == "t" else 0.0)


def _point(p: Point, width: float) -> np.ndarray:
    return np.array([p[0], _ycoord(p[1], width)], dtype=float)


def _points(points, width: float) -> np.ndarray:
    return np.array([_point(p, width) for p in points], dtype=float)


def _expand(items, width: float, kerf: float | None) -> list:
    """The pieces of items in the frame of their origin (the centre of the sheet, or a
    lattice point), ``kerf``: that of the enclosing group."""
    out = []
    for item in items:
        if isinstance(item, Slit):
            w = item.kerf if item.kerf is not None else kerf
            ends = _segment_ends(_point((item.x, item.y), width), item.length, item.angle)
            out.append(Cut(ends, w or 0.0, "slit"))
        elif isinstance(item, PolyCut):
            w = item.kerf if item.kerf is not None else kerf
            out.append(Cut(_points(item.points, width), w or 0.0, "polyline"))
        elif isinstance(item, Crack):
            w = item.kerf if item.kerf is not None else kerf
            sign = -1.0 if item.edge == "b" else 1.0
            start = sign * 0.5 * width
            ends = np.array([[item.x, start], [item.x, start - sign * item.length]])
            out.append(Cut(ends, w or 0.0, "crack"))
        elif isinstance(item, HoleItem):
            out.append(Hole(_points(item.points, width)))
        elif isinstance(item, SolidItem):
            out.append(Solid(_points(item.points, width)))
        elif isinstance(item, EllipseItem):
            c = np.zeros(2) if item.at is None else _point(item.at, width)
            out.append(
                Solid(np.zeros((0, 2)), "ellipse", (c[0], c[1], item.a, item.b, item.angle % 180.0))
            )
        elif isinstance(item, StripItem):
            control = _points(item.points, width)
            out.append(Solid(np.zeros((0, 2)), "strip", (*control.ravel(), item.width)))
        elif isinstance(item, Group):
            inner = item.kerf if item.kerf is not None else kerf
            pieces = _unique(_expand(item.items, width, inner))
            for op in item.ops:
                if op[0] == "t":
                    p, n = op[1], op[2]
                    copies = [
                        _mapped(piece, 1.0, 1.0, (k - 0.5 * (n - 1)) * p, 0.0)
                        for k in range(n)
                        for piece in pieces
                    ]
                    pieces = _unique(copies)
                else:
                    sx, sy = {"mx": (-1.0, 1.0), "my": (1.0, -1.0), "i": (-1.0, -1.0)}[op[0]]
                    pieces = _unique(pieces + [_mapped(q, sx, sy, 0.0, 0.0) for q in pieces])
            out.extend(pieces)
        elif isinstance(item, CellSlit):  # pragma: no cover - placed by the lattice
            raise TypeError("a slit in fractions of the cell outside a motif")
        else:  # pragma: no cover
            raise TypeError(f"not an item of the notation: {item!r}")
    return out


def _extent(piece) -> tuple[float, float, float, float]:
    """The box ``(xmin, xmax, ymin, ymax)`` of a piece."""
    if isinstance(piece, Solid) and piece.shape == "ellipse":
        cx, cy, a, b, _ = piece.params
        r = max(a, b)
        return cx - r, cx + r, cy - r, cy + r
    if isinstance(piece, Solid) and piece.shape == "strip":
        control = np.asarray(piece.params[:8]).reshape(4, 2)
        h = 0.5 * piece.params[8]
        lo, hi = control.min(axis=0) - h, control.max(axis=0) + h
        return lo[0], hi[0], lo[1], hi[1]
    lo, hi = piece.points.min(axis=0), piece.points.max(axis=0)
    return lo[0], hi[0], lo[1], hi[1]


def _clip_polyline(points: np.ndarray, width: float) -> list[np.ndarray]:
    """The pieces of a polyline within the strip ``0 <= y <= W`` (the stretches along an
    edge left out)."""
    runs, current = [], []
    for a, b in itertools.pairwise(points):
        d = b - a
        if abs(d[1]) <= _TOL * max(1.0, np.abs(d).max()):
            inside = _TOL < a[1] < width - _TOL
            t0, t1 = (0.0, 1.0) if inside else (1.0, 0.0)
        else:
            ta, tb = (0.0 - a[1]) / d[1], (width - a[1]) / d[1]
            t0, t1 = max(0.0, min(ta, tb)), min(1.0, max(ta, tb))
        if t1 - t0 <= 1e-12:
            if current:
                runs.append(current)
                current = []
            continue
        p, q = a + t0 * d, a + t1 * d
        if current and t0 <= 1e-12:
            current.append(q)
        else:
            if current:
                runs.append(current)
            current = [p, q]
        if t1 < 1.0 - 1e-12:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    out = []
    for run in runs:
        pts = np.array(run)
        pts[:, 1] = np.clip(pts[:, 1], 0.0, width)
        if np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() > _TOL:
            out.append(pts)
    return out


def _clip_polygon(points: np.ndarray, width: float) -> np.ndarray | None:
    """A polygon cut by the strip ``0 <= y <= W`` (Sutherland-Hodgman), None where nothing
    of it is left."""
    poly = [np.asarray(p, dtype=float) for p in points]
    for bound, keep_above in ((0.0, True), (width, False)):
        out = []
        n = len(poly)
        for k in range(n):
            a, b = poly[k], poly[(k + 1) % n]
            ina = a[1] >= bound if keep_above else a[1] <= bound
            inb = b[1] >= bound if keep_above else b[1] <= bound
            if ina:
                out.append(a)
            if ina != inb:
                t = (bound - a[1]) / (b[1] - a[1])
                out.append(a + t * (b - a))
        poly = out
        if len(poly) < 3:
            return None
    pts = np.array(poly)
    area = 0.5 * abs(
        np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], -1))
    )
    return pts if area > _TOL**2 else None


def _with_outline(piece, tolerance: float = OUTLINE_TOLERANCE):
    if isinstance(piece, Solid) and piece.shape == "ellipse":
        return Solid(ellipse_outline(*piece.params, tolerance=tolerance), "ellipse", piece.params)
    if isinstance(piece, Solid) and piece.shape == "strip":
        control = np.asarray(piece.params[:8]).reshape(4, 2)
        return Solid(strip_outline(control, piece.params[8], tolerance), "strip", piece.params)
    return piece


def _clipped(piece, width: float) -> list:
    """A piece of a lattice cut by the free edges."""
    if isinstance(piece, Cut):
        return [Cut(p, piece.kerf, piece.kind) for p in _clip_polyline(piece.points, width)]
    _, _, y0, y1 = _extent(piece)
    if y0 >= -_TOL and y1 <= width + _TOL:
        return [piece]
    if y1 <= _TOL or y0 >= width - _TOL:
        return []
    poly = _clip_polygon(_with_outline(piece).points, width)
    if poly is None:
        return []
    return [Hole(poly)] if isinstance(piece, Hole) else [Solid(poly)]


def slot_pieces(
    points,
    kerf: float,
    width: float | None = None,
    overcut: float = OVERCUT,
    miter_limit: float = 4.0,
) -> list[np.ndarray]:
    """The slot of a cut with a kerf as convex polygons: each straight segment a rectangle
    of the width of the kerf, with square ends (half the kerf beyond them) at the two ends
    of the cut, and mitred wedges where the segments meet (bevelled beyond
    ``miter_limit``). An end on a free edge (``y = 0`` or ``y = width``) is carried
    ``overcut`` beyond it, so that the slot opens the edge cleanly."""
    pts = np.asarray(points, dtype=float)
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > _TOL]
    pts = pts[keep]
    if len(pts) < 2:
        return []
    h = 0.5 * float(kerf)
    closed = len(pts) > 3 and np.linalg.norm(pts[0] - pts[-1]) <= _TOL
    if closed:
        pts = pts[:-1]
    elif width is not None:
        for end, inner in ((0, 1), (-1, -2)):
            if abs(pts[end, 1]) <= _TOL or abs(pts[end, 1] - width) <= _TOL:
                d = pts[end] - pts[inner]
                pts[end] = pts[end] + max(overcut - h, 0.0) * d / np.linalg.norm(d)
    n = len(pts)
    count = n if closed else n - 1
    out = []
    tangent = []
    for k in range(count):
        a, b = pts[k], pts[(k + 1) % n]
        t = (b - a) / np.linalg.norm(b - a)
        tangent.append(t)
        e0 = h if (not closed and k == 0) else 0.0
        e1 = h if (not closed and k == count - 1) else 0.0
        nrm = np.array([-t[1], t[0]]) * h
        a0, b1 = a - e0 * t, b + e1 * t
        out.append(np.array([a0 - nrm, b1 - nrm, b1 + nrm, a0 + nrm]))
    joints = range(n) if closed else range(1, n - 1)
    for k in joints:
        t1, t2 = tangent[(k - 1) % count], tangent[k % count]
        turn = float(t1[0] * t2[1] - t1[1] * t2[0])
        cos = float(np.dot(t1, t2))
        if abs(turn) <= 1e-12 and cos > 0.0:
            continue
        side = -1.0 if turn > 0.0 else 1.0  # the outer side of the turn
        o1 = side * np.array([-t1[1], t1[0]])
        o2 = side * np.array([-t2[1], t2[0]])
        b = pts[k]
        if 1.0 + cos > 2.0 / miter_limit**2:
            m = b + h * (o1 + o2) / (1.0 + cos)
            wedge = np.array([b, b + h * o1, m, b + h * o2])
        else:
            wedge = np.array([b, b + h * o1, b + h * o2])
        area = 0.5 * abs(_cross2(wedge))
        if area > _TOL**2:
            out.append(wedge)
    return out


def _cross2(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# -- the design and its pattern -----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Pattern:
    """The pieces of a design on a sheet of ``length`` (along the pull) by ``width``, in
    the frame of the sheet (mm): the cuts, the holes and the solids, in the order of the
    string (the names ``cuts[i]``, ``holes[i]``, ``solids[i]`` of the checks). For a
    lattice, ``band``: the range in ``x`` of its columns, and ``lattice_points``."""

    length: float
    width: float
    cuts: tuple[Cut, ...] = ()
    holes: tuple[Hole, ...] = ()
    solids: tuple[Solid, ...] = ()
    band: tuple[float, float] | None = None
    lattice_points: np.ndarray | None = None
    text: str = ""

    @property
    def n_pieces(self) -> int:
        return len(self.cuts) + len(self.holes) + len(self.solids)

    @property
    def size(self) -> tuple[float, float]:
        return float(self.length), float(self.width)

    def cut_length(self) -> float:
        """The total length of the cuts (mm)."""
        return float(sum(c.length for c in self.cuts))

    def slots(self, overcut: float = OVERCUT) -> list[np.ndarray]:
        """The convex polygons removed by the cuts with a kerf (:func:`slot_pieces`)."""
        out = []
        for cut in self.cuts:
            if cut.kerf > 0.0:
                out.extend(slot_pieces(cut.points, cut.kerf, self.width, overcut))
        return out

    def key(self) -> str:
        """The geometry key of the pattern (:func:`geometry_key`)."""
        return _pattern_key(self)

    def __repr__(self) -> str:
        return (
            f"Pattern({self.length:g} x {self.width:g} mm: {len(self.cuts)} cuts, "
            f"{len(self.holes)} holes, {len(self.solids)} solids)"
        )


@dataclass(frozen=True, eq=False)
class Design:
    """A string parsed: the items of the free form, or the lattice. ``str()`` of it is its
    canonical string; :meth:`pattern` places it on a sheet."""

    items: tuple = ()
    lattice: Lattice | None = None
    text: str = field(default="", compare=False)

    @property
    def form(self) -> str:
        """ "free" or "lattice"."""
        return "lattice" if self.lattice is not None else "free"

    @property
    def canonical(self) -> str:
        return _print(self.lattice if self.lattice is not None else self.items)

    def __str__(self) -> str:
        return self.canonical

    def __repr__(self) -> str:
        return f"Design({self.canonical!r})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Design) and self.canonical == other.canonical

    def __hash__(self) -> int:
        return hash(self.canonical)

    def pattern(self, length: float, width: float) -> Pattern:
        """The pieces of the design on a sheet of ``length`` (along the pull) by
        ``width``."""
        length, width = float(length), float(width)
        if not (length > 0.0 and width > 0.0):
            raise ValueError("the sheet needs a positive length and width")
        if self.lattice is None:
            pieces = _unique(_expand(self.items, width, None))
            pieces = [_mapped(p, 1.0, 1.0, 0.5 * length, 0.5 * width) for p in pieces]
            return _pattern(length, width, pieces, text=self.text or self.canonical)
        return _lattice_pattern(self.lattice, length, width, self.text or self.canonical)

    def key(self, length: float, width: float) -> str:
        """The geometry key of the design on a sheet of ``length`` by ``width``."""
        return self.pattern(length, width).key()


def _pattern(length, width, pieces, band=None, lattice_points=None, text="") -> Pattern:
    pieces = [_with_outline(p) for p in pieces]
    return Pattern(
        length,
        width,
        tuple(p for p in pieces if isinstance(p, Cut)),
        tuple(p for p in pieces if isinstance(p, Hole)),
        tuple(p for p in pieces if isinstance(p, Solid)),
        band,
        lattice_points,
        text,
    )


def _lattice_pattern(lat: Lattice, length: float, width: float, text: str) -> Pattern:
    px, py = lat.px, lat.py
    x0 = 0.5 * (length - (lat.n - 1) * px)
    band = (x0, x0 + (lat.n - 1) * px)
    motif = []  # (piece in the frame of its lattice point, subject to the band)
    for item in lat.motif:
        if isinstance(item, CellSlit):
            centre = np.array([float(item.u) * px, float(item.v) * py])
            motif.append((Cut(_segment_ends(centre, item.length, item.angle), 0.0, "slit"), True))
        else:
            motif.extend((p, False) for p in _unique(_expand([item], width, None)))
    ext = np.array([_extent(p) for p, _ in motif])
    ymin, ymax = ext[:, 2].min(), ext[:, 3].max()
    pieces, points = [], []
    for i in range(lat.n):
        x = x0 + i * px
        y0 = 0.5 * width + lat.o + float(i * lat.s) * py
        for j in range(math.floor((-ymax - y0) / py) - 1, math.ceil((width - ymin - y0) / py) + 2):
            y = y0 + j * py
            if not (y + ymax > 0.0 and y + ymin < width):
                continue
            if -_TOL <= y <= width + _TOL:
                points.append((x, y))
            for piece, banded in motif:
                placed = _mapped(piece, 1.0, 1.0, x, y)
                if banded:
                    lo, hi = placed.points[:, 0].min(), placed.points[:, 0].max()
                    if lo < band[0] - _TOL or hi > band[1] + _TOL:
                        continue
                pieces.extend(_clipped(placed, width))
    pieces = [p for p in pieces if not (isinstance(p, Cut) and p.length < lat.e - 1e-9)]
    return _pattern(
        length,
        width,
        _unique(pieces),
        band=band,
        lattice_points=np.array(points, dtype=float).reshape(-1, 2),
        text=text,
    )


# -- entry points --------------------------------------------------------------------------------


def parse(text: str) -> Design:
    """The design written by a string (a :class:`Design`); :class:`NotationError` if the
    string is not written in the notation, with the position of the fault."""
    if isinstance(text, Design):
        return text
    if not isinstance(text, str):
        raise TypeError(f"a string of the notation, not {type(text).__name__}")
    result = _Parser(text).parse()
    if isinstance(result, Lattice):
        return Design((), result, text)
    return Design(result, None, text)


def canonical(text: str | Design) -> str:
    """The canonical string of a design: its numbers rounded to 1 um, its fractions
    reduced, the pieces of every group sorted and without repeats (printing it again
    returns it)."""
    return parse(text).canonical


def expand(text: str | Design, length: float, width: float) -> Pattern:
    """The pieces of a design on a sheet of ``length`` (along the pull) by ``width``
    (a :class:`Pattern`, in the frame of the sheet: ``x`` from the clamped end ``x = 0``,
    ``y`` from the bottom edge)."""
    return parse(text).pattern(length, width)


def _network(cuts) -> list[tuple[np.ndarray, bool]]:
    """The cuts of zero width as the chains of their network: their segments split
    wherever they meet, joined through the points where exactly two meet; a chain runs
    between ends, crossings and junctions, or around a loop (``(points, closed)``). Two
    slits end to end and the polyline through them, two crossing slits and their four
    arms, have the same chains."""
    from morphogen.kirigami.mesh import _arrangement

    segs = [np.stack([c.points[:-1], c.points[1:]], axis=1) for c in cuts if len(c.points) > 1]
    segs = np.concatenate(segs) if segs else np.zeros((0, 2, 2))
    segs = segs[np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1) > _TOL]
    if not len(segs):
        return []
    vertices, edges, _ = _arrangement(segs, np.ones(len(segs), dtype=int), _TOL)
    deg = np.bincount(edges.ravel(), minlength=len(vertices))
    adj: list[list[int]] = [[] for _ in range(len(vertices))]
    for e, (u, v) in enumerate(edges):
        adj[u].append(e)
        adj[v].append(e)
    used = np.zeros(len(edges), dtype=bool)

    def follow(v: int, e: int) -> list[int]:
        pts = [v]
        while True:
            used[e] = True
            u, w = edges[e]
            v = w if u == v else u
            pts.append(v)
            if deg[v] != 2:
                return pts
            e = adj[v][0] if adj[v][0] != e else adj[v][1]
            if used[e]:
                return pts

    chains = []
    for v in np.flatnonzero(deg != 2):
        for e in adj[v]:
            if not used[e]:
                chains.append((vertices[follow(int(v), e)], False))
    for e in np.flatnonzero(~used):
        if not used[e]:
            chains.append((vertices[follow(int(edges[e][0]), int(e))], True))
    return chains


def _pattern_key(pattern: Pattern) -> str:
    cx, cy = 0.5 * pattern.length, 0.5 * pattern.width
    zero = [c for c in pattern.cuts if c.kerf <= 0.0]
    pieces = [
        p
        for p in (*pattern.cuts, *pattern.holes, *pattern.solids)
        if not (isinstance(p, Cut) and p.kerf <= 0.0)
    ]
    chains = [(pts - (cx, cy), closed) for pts, closed in _network(zero)]
    variants = []
    for sx, sy in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
        keys = {
            piece_key(
                _mapped(_mapped(p, 1.0, 1.0, -cx, -cy), sx, sy, 0.0, 0.0), KEY_PRECISION, True
            )
            for p in pieces
        }
        for pts, closed in chains:
            q = pts * (sx, sy)
            if closed:
                keys.add(("L", _cyclic_key(_simplified(q, True, 1e-6), KEY_PRECISION)))
            else:
                keys.add(piece_key(Cut(q), KEY_PRECISION, True))
        variants.append(repr(sorted(keys)))
    size = _rounded([pattern.length, pattern.width], KEY_PRECISION)
    text = f"kirigami/1;{size[0]}x{size[1]};" + min(variants)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def geometry_key(
    text: str | Design | Pattern, length: float | None = None, width: float | None = None
) -> str:
    """The geometry key of a design on a sheet of ``length`` by ``width`` (12 hexadecimal
    digits): a hash of its cut geometry, coordinates rounded to 0.01 mm, the same however
    the design is written and under the two mirror symmetries of the sheet; a
    :class:`Pattern` carries its sheet."""
    if isinstance(text, Pattern):
        return _pattern_key(text)
    if length is None or width is None:
        raise ValueError("the geometry key depends on the sheet: give its length and width")
    return parse(text).key(length, width)


def _slit_or_cut(cut: Cut, length: float, width: float) -> str:
    """A cut written in the free form: a crack, a slit or a polyline."""
    pts = cut.points - np.array([0.5 * length, 0.5 * width])
    kerf = "k" + _num(cut.kerf) if cut.kerf > 0.0 else ""
    if len(pts) == 2:
        (xa, ya), (xb, yb) = pts
        d = pts[1] - pts[0]
        on = [abs(abs(y) - 0.5 * width) <= _TOL for y in (ya, yb)]
        if abs(d[0]) <= _TOL and on[0] != on[1]:
            x = xa if on[0] else xb
            edge = "t" if (ya if on[0] else yb) > 0 else ""
            return f"K{_num(abs(yb - ya))}@{_num(x)}{edge}{kerf}"
        angle = math.degrees(math.atan2(d[1], d[0])) % 180.0
        whole = round(angle) % 180
        if abs(angle - round(angle)) <= 1e-7:
            letter = {0: "H", 90: "V", 45: "D", 135: "A"}.get(whole, f"R{whole}:")
            c = 0.5 * (pts[0] + pts[1])
            return f"{letter}{_num(np.linalg.norm(d))}@{_num(c[0])},{_num(c[1])}{kerf}"
    return "C(" + ";".join(f"{_num(x)},{_num(y)}" for x, y in pts) + ")" + kerf


def freeform(pattern: Pattern) -> str:
    """The pieces of a pattern written in the free form, every piece by itself (``x`` from
    the middle of the sheet, ``y`` from its centre line, to 1 um): the straight cuts as
    slits, those from a free edge across it as cracks, the others as polylines; the holes
    and solids as polygons, ellipses and strips as such. The canonical string of the
    pattern as a list: the same geometry key as the design it came from."""
    cx, cy = 0.5 * pattern.length, 0.5 * pattern.width
    items = [_slit_or_cut(c, pattern.length, pattern.width) for c in pattern.cuts]
    for hole in pattern.holes:
        items.append(
            "X(" + ";".join(f"{_num(x - cx)},{_num(y - cy)}" for x, y in hole.points) + ")"
        )
    for solid in pattern.solids:
        if solid.shape == "ellipse":
            x, y, a, b, angle = solid.params
            items.append(f"+E({_num(a)},{_num(b)},{_num(angle)})@{_num(x - cx)},{_num(y - cy)}")
        elif solid.shape == "strip":
            control = np.asarray(solid.params[:8]).reshape(4, 2) - (cx, cy)
            pts = ";".join(f"{_num(x)},{_num(y)}" for x, y in control)
            items.append(f"+B({pts})w{_num(solid.params[8])}")
        else:
            items.append(
                "+(" + ";".join(f"{_num(x - cx)},{_num(y - cy)}" for x, y in solid.points) + ")"
            )
    if not items:
        raise ValueError("a pattern without pieces has no string")
    return canonical(";".join(items))


def same_design(a: str | Design, b: str | Design, length: float, width: float) -> bool:
    """Whether two strings cut the same pattern on a sheet of ``length`` by ``width``."""
    return geometry_key(a, length, width) == geometry_key(b, length, width)
