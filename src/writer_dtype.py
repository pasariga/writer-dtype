"""Derive NumPy dtypes for raw records produced by a matching C writer build."""

from pathlib import Path
import numpy as np
from elftools.elf.elffile import ELFFile


class LayoutError(ValueError):
    """Record layout cannot be represented by this implementation."""


def _v(d, k, default=None):
    a = d.attributes.get("DW_AT_" + k)
    return default if a is None else a.value


def _const(d, k, default=None):
    a = d.attributes.get("DW_AT_" + k)
    if a is None:
        return default
    if a.form not in {
        "DW_FORM_sdata",
        "DW_FORM_udata",
        "DW_FORM_data1",
        "DW_FORM_data2",
        "DW_FORM_data4",
        "DW_FORM_data8",
        "DW_FORM_implicit_const",
    }:
        raise LayoutError(f"nonconstant {k}")
    return a.value


def _name(d):
    return _v(d, "name", b"").decode("utf-8")


def _layout(d, byteorder, active=frozenset()):
    if d.offset in active:
        raise LayoutError("cyclic value type")
    visited = active | {d.offset}
    t = d.tag.removeprefix("DW_TAG_")
    if t != "base_type" and "DW_AT_endianity" in d.attributes:
        raise LayoutError("unsupported type-level endian override")

    def child(n):
        return _layout(n, byteorder, visited)

    def ref(n):
        if "DW_AT_type" not in n.attributes:
            raise LayoutError("missing member type")
        return n.get_DIE_from_attribute("DW_AT_type")

    if t in {"typedef", "const_type", "volatile_type"}:
        return child(ref(d))
    if t == "base_type":
        size = _const(d, "byte_size")
        code = {2: "b", 4: "f", 5: "i", 6: "i", 7: "u", 8: "u"}.get(
            _const(d, "encoding")
        )
        if (
            code is None
            or size not in (1, 2, 4, 8)
            or code == "b"
            and size != 1
            or code == "f"
            and size not in (4, 8)
        ):
            raise LayoutError("unsupported numeric representation")
        order = {0: byteorder, 1: ">", 2: "<"}.get(_const(d, "endianity", 0))
        if order is None:
            raise LayoutError("unknown endian override")
        return np.dtype(f"{order}{code}{size}")
    if t == "array_type":
        children = list(d.iter_children())
        if (
            not children
            or _v(d, "ordering", 0) != 0
            or any("DW_AT_" + k in d.attributes for k in ("byte_stride", "bit_stride"))
        ):
            raise LayoutError("unsupported array order/stride")
        shape = []
        for r in children:
            if (
                r.tag != "DW_TAG_subrange_type"
                or _const(r, "lower_bound", 0) != 0
                or any(
                    "DW_AT_" + k in r.attributes for k in ("byte_stride", "bit_stride")
                )
            ):
                raise LayoutError("unsupported array subrange")
            size = _const(r, "count")
            if size is None:
                upper = _const(r, "upper_bound")
                if upper is None:
                    raise LayoutError("flexible/dynamic array")
                size = upper + 1
            if size <= 0:
                raise LayoutError("zero-sized array")
            shape.append(size)
        return np.dtype((child(ref(d)), tuple(shape)))
    if t != "structure_type":
        raise LayoutError("unsupported " + t)
    size = _const(d, "byte_size")
    if not size or _v(d, "declaration"):
        raise LayoutError("incomplete/empty struct")
    names = []
    formats = []
    offsets = []
    end = 0
    for m in d.iter_children():
        if m.tag != "DW_TAG_member":
            raise LayoutError("unsupported struct child " + m.tag)
        if any(
            "DW_AT_" + k in m.attributes
            for k in ("bit_size", "bit_offset", "data_bit_offset")
        ):
            raise LayoutError("bit-field")
        if "DW_AT_endianity" in m.attributes:
            raise LayoutError("unsupported member-level endian override")
        name = _name(m)
        off = _const(m, "data_member_location")
        if not name or name in names or off is None:
            raise LayoutError("unnamed/duplicate/unlocated member")
        fmt = child(ref(m))
        if off < end or off + fmt.itemsize > size:
            raise LayoutError("overlapping/out-of-bounds fields")
        names.append(name)
        formats.append(fmt)
        offsets.append(off)
        end = off + fmt.itemsize
    if not names:
        raise LayoutError("empty record")
    return np.dtype(dict(names=names, formats=formats, offsets=offsets, itemsize=size))


def record_dtype(image, struct_tag):
    """Exact C struct tag, fixed numeric members only. Trusted, matching ELF input."""
    with Path(image).open("rb") as f:
        elf = ELFFile(f)
        # Restrict to target ABIs on which this version's scalar interpretation was exercised.
        if elf.header.e_machine not in ("EM_386", "EM_X86_64"):
            raise LayoutError("untested target ABI")
        if not elf.has_dwarf_info(strict=True):
            raise LayoutError("no embedded debug information")
        if elf.get_section_by_name(".debug_types") or elf.get_section_by_name(
            ".zdebug_types"
        ):
            raise LayoutError("separate type-unit sections unsupported")
        dwarf = elf.get_dwarf_info(follow_links=False)
        found = []
        for cu in dwarf.iter_CUs():
            if cu["version"] not in (4, 5):
                raise LayoutError("only DWARF 4/5 supported")
            if _v(cu.get_top_DIE(), "language") not in (1, 2, 12, 29, 44):
                continue
            for d in cu.iter_DIEs():
                if (
                    d.tag == "DW_TAG_structure_type"
                    and _name(d) == struct_tag
                    and not _v(d, "declaration")
                ):
                    found.append(_layout(d, "<" if elf.little_endian else ">"))
        if not found:
            raise LayoutError("C struct definition not found")
        if any(x != found[0] for x in found[1:]):
            raise LayoutError("same tag has conflicting layouts")
        return found[0]


def records(image, struct_tag, buffer):
    """Read-only, zero-copy view. Buffer must contain whole, unframed, native records."""
    mv = memoryview(buffer)
    if not mv.c_contiguous:
        raise LayoutError("noncontiguous buffer")
    dtype = record_dtype(image, struct_tag)
    if mv.nbytes % dtype.itemsize:
        raise LayoutError("partial record")
    return np.frombuffer(mv.toreadonly(), dtype=dtype)
