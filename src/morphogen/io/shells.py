"""The sections of homogenized plates for the codes of structures: the stiffness of a periodic
plate (:func:`~morphogen.homogenization.plates.plate_stiffness`) as the section of the
shells that model it.

Abaqus (:func:`write_abaqus_section`): ``*SHELL GENERAL SECTION`` of the stiffness given
directly, without a material — its 21 terms ``D11, D12, D22, D13, D23, D33, D14...
D66``, the upper triangle by columns, eight per line, in the order of the section forces
``N11, N22, N12, M11, M22, M12`` and of the section strains ``e11, e22, g12, k11, k22,
k12`` (the engineering shear and twist): morphoGen's ``[[A, B], [B^T, D]]`` as it is —,
and, with the transverse shear of the plate (``shear=True``, the property ``plate_shear``),
``*TRANSVERSE SHEAR STIFFNESS`` ``K11, K22, K12``: its shear stiffness of Reissner and
Mindlin per unit width, which the shells of Abaqus that shear (S4R, S3R...) need when the
section is given by its stiffness. The axes 1 and 2 of the section are those of the cell
(``x`` and ``y``): an ``*ORIENTATION`` on the section turns them. The thermal resultants are
not written (a section given by its stiffness has no material to expand).
:func:`read_abaqus_section` reads them back.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["abaqus_section", "read_abaqus_section", "write_abaqus_section"]


def _numbers(values, per_line: int = 8) -> list[str]:
    """Data lines of at most ``per_line`` numbers, as Abaqus reads them."""
    text = [f"{float(v):.13g}" for v in values]  # 20 characters at most
    return [", ".join(text[k : k + per_line]) for k in range(0, len(text), per_line)]


def abaqus_section(result: dict, *, elset: str = "PLATE", comment: str | None = None) -> str:
    """The lines of the Abaqus section of a plate (see the module) from the results of
    :func:`~morphogen.homogenization.plates.plate_stiffness` (``tensor``, and
    ``shear_stiffness`` when its transverse shear was computed), for the element set
    ``elset``."""
    tensor = np.asarray(result["tensor"], dtype=float)
    if tensor.shape != (6, 6):
        raise ValueError("the stiffness of a plate: the 6 x 6 [[A, B], [B^T, D]]")
    name = str(elset).strip()
    if not name or any(c in name for c in ", \n"):
        raise ValueError(f"elset: a name of Abaqus (no comma, space or new line), not {elset!r}")
    upper = [tensor[i, j] for j in range(6) for i in range(j + 1)]
    lines = [f"** {text}" for text in (comment or "").splitlines()]
    thickness = result.get("thickness")
    lines.append("** The section of a periodic plate homogenized by morphoGen: [N; M] = "
                 "[[A, B], [B^T, D]] [e; k]")  # fmt: skip
    if thickness is not None:
        lines.append(f"** (its cell {float(thickness):.15g} thick; axes 1 and 2: x and y)")
    lines.append(f"*SHELL GENERAL SECTION, ELSET={name}")
    lines += _numbers(upper)
    if "shear_stiffness" in result:
        f = np.asarray(result["shear_stiffness"], dtype=float)
        lines.append("** the transverse shear of Reissner and Mindlin (the bending gradient)")
        lines.append("*TRANSVERSE SHEAR STIFFNESS")
        lines += _numbers([f[0, 0], f[1, 1], f[0, 1]])
    return "\n".join(lines) + "\n"


def write_abaqus_section(path, result: dict, *, elset: str = "PLATE",
                         comment: str | None = None) -> Path:  # fmt: skip
    """Write the Abaqus section of a plate (:func:`abaqus_section`) to ``path``, a file to
    include in an input (``*INCLUDE, INPUT=...``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(abaqus_section(result, elset=elset, comment=comment), encoding="utf-8")
    return path


def _keyword(line: str) -> tuple[str, dict[str, str]]:
    """The name and the parameters of a line of keywords."""
    parts = [p.strip() for p in line[1:].split(",")]
    params = {}
    for part in parts[1:]:
        key, _, value = part.partition("=")
        params[key.strip().upper()] = value.strip()
    return parts[0].upper(), params


def read_abaqus_section(path) -> dict:
    """The sections of shells given by their stiffness in an Abaqus input (or an included
    file): ``{elset: {"tensor": 6 x 6, "shear_stiffness": 2 x 2 or absent}}``, the
    symmetric stiffness of each ``*SHELL GENERAL SECTION`` without a material and the
    ``*TRANSVERSE SHEAR STIFFNESS`` that follows it."""
    out: dict[str, dict] = {}
    current, block, numbers = None, None, []

    def close():
        if current is None or block is None:
            return
        if block == "SECTION":
            if len(numbers) != 21:
                raise ValueError(f"{path}: the section {current}: 21 terms, not {len(numbers)}")
            tensor = np.zeros((6, 6))
            k = 0
            for j in range(6):
                for i in range(j + 1):
                    tensor[i, j] = tensor[j, i] = numbers[k]
                    k += 1
            out[current]["tensor"] = tensor
        elif block == "SHEAR":
            if len(numbers) != 3:
                raise ValueError(f"{path}: the transverse shear of {current}: K11, K22, K12")
            k11, k22, k12 = numbers
            out[current]["shear_stiffness"] = np.array([[k11, k12], [k12, k22]])

    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            close()
            name, params = _keyword(line)
            numbers = []
            if name == "SHELL GENERAL SECTION" and "MATERIAL" not in params:
                current, block = params.get("ELSET"), "SECTION"
                out.setdefault(current, {})
            elif name == "TRANSVERSE SHEAR STIFFNESS" and current is not None:
                block = "SHEAR"
            else:
                current = None if name.endswith("SECTION") else current
                block = None
            continue
        if block is not None:
            numbers += [float(v) for v in line.split(",") if v.strip()]
    close()
    return out
