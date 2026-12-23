"""Exercise a real GSL writer and independent GSL readback, then NumPy/pandas."""

from pathlib import Path
import os
import json
import shlex
import subprocess as sp
import tempfile
import numpy as np
from writer_dtype import record_dtype

ROOT = Path(__file__).resolve().parent


def main():
    results = []
    includes = shlex.split(os.environ.get("GSL_CFLAGS", ""))
    libs = shlex.split(os.environ.get("GSL_LIBS", "-lgsl -lgslcblas -lm"))
    with tempfile.TemporaryDirectory() as work:
        wd = Path(work)
        for mode in ("natural", "packed"):
            out = wd / ("writer-" + mode)
            data = wd / (mode + ".nt")
            sp.run(
                [
                    "gcc",
                    "-std=c11",
                    "-g",
                    "-O2",
                    *includes,
                    *(["-DPACK_ROWS"] if mode == "packed" else []),
                    str(ROOT / "gsl_writer.c"),
                    "-o",
                    str(out),
                    *libs,
                ],
                check=True,
            )
            v, n, k, total, size = sp.check_output([out, data], text=True).split()
            dtype = record_dtype(out, "Observation")
            a = np.memmap(data, dtype=dtype, mode="r")
            m = (a["status"] > 0) & (a["sensor"] == 3)
            assert (len(a), int(m.sum()), a["level"][m].sum()) == (
                int(n),
                int(k),
                float(total),
            )
            assert np.array_equal(a["sensor"], np.arange(2048) % 13) and np.array_equal(
                a["status"], np.arange(2048) % 5 - 2
            )
            assert np.array_equal(a["level"], (np.arange(2048) % 43 - 21) / 4)
            assert dtype.itemsize == int(size) and not a.flags.writeable
            results.append(
                dict(
                    gsl=v,
                    mode=mode,
                    bytes=data.stat().st_size,
                    row_size=dtype.itemsize,
                    records=len(a),
                    selection=int(m.sum()),
                    sum=float(a["level"][m].sum()),
                    all_fields_equal=True,
                )
            )
            del a
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
