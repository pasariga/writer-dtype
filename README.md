# writer-dtype

Already have raw measurements emitted as C structures? Use the **matching writer build** to read them as NumPy records without transcribing field offsets into Python. This is a small, experimental **library** for offline scientific data analysis, not a log collector or a general binary-format detector.

```bash
python -m pip install .
```

```python
import numpy as np
from writer_dtype import record_dtype, records

# The producer used e.g. fwrite(rows, sizeof(struct Observation), count, out).
dt = record_dtype("collector-with-debug", "Observation")
rows = np.memmap("observations.bin", mode="r", dtype=dt)
print(rows["level"][(rows["sensor"] == 3) & (rows["status"] > 0)].sum())

# For bytes or another contiguous buffer:
view = records("collector-with-debug", "Observation", raw_bytes)
```

`dt` is an ordinary NumPy structured dtype: use it with `fromfile`, `frombuffer`, or `memmap`. For flat scalar columns, `pandas.DataFrame(rows)` also works; pandas can copy data and does not directly turn a multidimensional field into one scalar column. Extract such fields with NumPy first.

## When this is the right tool

The producer writes **complete, consecutive, unframed native C objects** and the binary and recording are from the **same writer build**. A GNU Scientific Library N-tuple written using `gsl_ntuple_create(..., &row, sizeof row)` and `gsl_ntuple_write` is one example. Archive the matching executable or object alongside each recording, ideally recording its identity in metadata at acquisition time. **The library cannot tell from raw samples whether you supplied the right writer or type.** A wrong layout of the same size can produce entirely plausible wrong values.

If the application serializes fields, rewrites byte order independently, compresses or frames records, or truncates them, use its format reader instead. No addresses are dereferenced. The ELF need not execute and is never run by this library. Supply trusted local files; this is not an adversarial parser or forensic tool. For new interchange formats, prefer a self-describing file format over emitting raw C records.

## Alpha scope

- Trusted Linux x86-64 or i386 ELF with embedded DWARF 4/5 containing a **named C structure tag**, e.g. `struct Observation`. Supply `"Observation"`, not `"struct Observation"`. This alpha does not look up typedef names or follow external debug files, and does not support separate type-unit sections. GCC 14.2 x86-64 executables and a GCC i386 relocatable object were tested; no assertion of compatibility with every compiler, producer flag or DWARF extension.
- Fixed-size signed/unsigned integers (including char fields represented as integers), bool, 32/64-bit IEEE floating point on the supported targets, non-overlapping named members, nested structures and fixed rectangular C arrays. Offsets, whole-record stride and scalar byte order come from emitted debug information. Ignores C alignment as a requirement for allocating records; this is a **read-side** array description, not an FFI type. Packed fields may be unaligned.
- Pointers, unions, bit-fields, flexible/dynamic arrays, unnamed members and incomplete records are not supported. Conflicting layouts with the same tag in different compilation units are refused. Absent debug information or an optimized-away type cannot be reconstructed.
- `records` rejects a noncontiguous buffer or partial last record and returns a read-only NumPy view. A read-only view is **not an immutable snapshot** when its owner holds a mutable buffer. For repeated reads, obtain the dtype once and pass it to NumPy directly. Do not use `fromfile` to infer a record length or guarantee complete rows; if needed, check input length modulo `dt.itemsize`.
- Tested for little-endian x86 ELF with both the normal scalar storage order and GCC's explicitly reversed, big-endian scalar storage order. No whole big-endian target ABI has been tested. Byte order or other semantics not described by the producer's debug information cannot be recovered. Only supports ordinary, fixed-width C data, not application-level units, encodings or validation.

## Evidence, comparisons and reproduction

* **Real GSL 2.8 / NumPy 2.3.5.** An original program used the actual GSL writer and reader. Its 2,048 rows under each layout (24-byte naturally aligned vs 11-byte packed) matched column by column in NumPy. The same filter selected 64 rows and summed to 22.5 in C and Python. This verifies a data path, not a performance claim or GSL endorsement.
* **pandas Cookbook.** Its unmodified version 2.2.3 C example and documented NumPy dtype decoded all ten rows on their intended native build. Rebuilding only that C example with `-fpack-struct=1` changed its stride from 24 to 16. The original manual dtype then decoded six incorrect rows, while the writer-derived dtype decoded all ten. The example already warns about platform-specific offsets; nothing here identifies a pandas bug.
* **Alternatives:** use [pycstruct](https://github.com/midstar/pycstruct) when you have C headers and the right configuration or want to specify a schema; its dtype interface can already represent these layouts. Use [pahole](https://github.com/acmel/dwarves/blob/master/man-pages/pahole.1) for displaying or inspecting raw records with type information. For one fixed known layout, a hand-written NumPy dtype is simpler. This library adds value specifically when the writer build, rather than a re-parsed header or manually maintained dtype, is the available source of truth.
* Sources: [pandas Cookbook: binary files](https://pandas.pydata.org/docs/user_guide/cookbook.html#binary-files), [GSL N-tuples](https://www.gnu.org/software/gsl/doc/html/ntuple.html), [NumPy structured arrays](https://numpy.org/doc/stable/user/basics.rec.html).

From a source checkout on Linux with GCC and GNU objcopy:

```bash
python -m pip install '.[test]'
python tests/checks.py
# Optional: with the development headers and libraries for GNU GSL installed:
python tests/gsl_checks.py
# Optional: test unchanged upstream example; local download only.
curl -fLsS https://raw.githubusercontent.com/pandas-dev/pandas/v2.2.3/doc/source/user_guide/cookbook.rst -o /tmp/pandas-2.2.3-cookbook.rst
python tests/checks.py --cookbook /tmp/pandas-2.2.3-cookbook.rst
```

Optional `--pahole /path/to/pahole` runs a human-readable comparison. A cross-enabled x86 GCC that can compile `-m32 -c` suffices for the ILP32 check: it verifies compiler-emitted object data, not a device run. GSL test overrides: `GSL_CFLAGS`, `GSL_LIBS`. The distribution contains only original code; no third-party sources, installed dependencies, external data or writer binaries are bundled. MIT license; dependencies retain their own licenses.
