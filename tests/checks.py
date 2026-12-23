"""Run original fixtures; optional path to pandas 2.2.3 cookbook.rst as an upstream holdout."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
from writer_dtype import record_dtype, records, LayoutError

P = Path(__file__).resolve().parent
CC = os.environ.get("CC", "gcc")


def run(cmd, **options):
    return subprocess.run(cmd, check=True, capture_output=True, **options).stdout


def must_reject(f):
    try:
        f()
    except LayoutError as e:
        return str(e)
    raise AssertionError("should refuse")


def checks(cookbook=None, pahole=None):
    result = {
        "gcc": run([CC, "--version"]).decode().splitlines()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "runs": [],
        "refusals": {},
    }
    with tempfile.TemporaryDirectory() as td:
        wd = Path(td)

        def compile(src, name, *flags):
            image = wd / name
            run([CC, "-std=gnu11", "-g", "-O2", *flags, str(src), "-o", str(image)])
            return image

        def dtype_desc(d):
            return {"size": d.itemsize, "offsets": [d.fields[n][1] for n in d.names]}

        for flags in [
            [],
            ["-fpack-struct=1"],
            ["-fsso-struct=big-endian"],
            ["-fpack-struct=1", "-fsso-struct=big-endian"],
            ["-gdwarf-4"],
            ["-gdwarf-4", "-fsso-struct=big-endian"],
        ]:
            image = compile(P / "sample.c", "example", *flags)
            data = run([image])
            a = records(image, "Reading", data)
            assert (
                len(a) == 12
                and not a.flags.writeable
                and np.shares_memory(a, np.frombuffer(data, "u1"))
            )
            want = np.arange(12)
            np.testing.assert_array_equal(a["station"], want + 1)
            np.testing.assert_array_equal(a["cycle"], want + 100000)
            np.testing.assert_array_equal(a["mean"], (want + 1) * 0.25)
            np.testing.assert_array_equal(
                a["grid"]["cell"], np.arange(72).reshape(12, 2, 3) - 200
            )
            result["runs"].append(
                {"flags": flags, "records": len(a), "dtype": dtype_desc(a.dtype)}
            )
            if not flags:
                mutable = bytearray(data)
                view = records(image, "Reading", mutable)
                mutable[0] = 88
                assert not view.flags.writeable and int(view["station"][0]) == 88
                result["refusals"]["noncontiguous"] = must_reject(
                    lambda: records(image, "Reading", memoryview(mutable)[::2])
                )
                result["refusals"]["partial"] = must_reject(
                    lambda: records(image, "Reading", data[:-1])
                )
                result["refusals"]["unknown-tag"] = must_reject(
                    lambda: records(image, "Other", data)
                )
                if pahole:
                    raw = wd / "sample.bin"
                    raw.write_bytes(data)
                    probe = subprocess.run(
                        [
                            pahole,
                            "-F",
                            "dwarf",
                            "-C",
                            "Reading",
                            "--prettify",
                            str(raw),
                            "--count",
                            "2",
                            image,
                        ],
                        capture_output=True,
                        text=True,
                    )
                    out = probe.stdout
                    assert ".cycle = 100000" in out and ".cycle = 100001" in out
                    result["pahole"] = {
                        "exit": probe.returncode,
                        "version": run([pahole, "--version"]).decode().strip(),
                        "example": out,
                    }
        # Output bytes from the installed ILP32 compiler (non-native unsigned-long size).
        # No 32-bit libc is needed. This is an object data-section oracle, not a device or fwrite run.
        src = wd / "ilp.c"
        src.write_text(
            'struct Pair { char key; unsigned long val; }; const struct Pair a[2] __attribute__((section(".observations")))={{1,1234567UL},{2,4000000000UL}};\n'
        )
        obj = wd / "ilp.o"
        raw = wd / "ilp.raw"
        run([CC, "-m32", "-g", "-c", src, "-o", obj])
        run(["objcopy", "--dump-section", f".observations={raw}", obj])
        a = records(obj, "Pair", raw.read_bytes())
        assert (
            a["key"].tolist() == [1, 2]
            and a["val"].tolist() == [1234567, 4000000000]
            and a.dtype.itemsize == 8
        )
        result["i386_object"] = dtype_desc(a.dtype)
        bad = wd / "negative.c"
        bad.write_text(
            "struct Bits{unsigned sample:5;}; struct Flex{int n; long tail[];}; struct Ptr{double *p;}; struct Bits b; struct Flex f; struct Ptr p; int main(void){return b.sample+f.n+(p.p!=0);}\n"
        )
        image = compile(bad, "negative")
        for kind in ["Bits", "Flex", "Ptr"]:
            result["refusals"][kind] = must_reject(lambda: record_dtype(image, kind))
        bare = compile(bad, "no-debug", "-g0")
        result["refusals"]["no-debug"] = must_reject(lambda: record_dtype(bare, "Bits"))
        one = wd / "a.c"
        two = wd / "b.c"
        one.write_text(
            "struct Shared{int t;}; struct Shared a; int main(void){return a.t;}\n"
        )
        two.write_text("struct Shared{double t;}; struct Shared b;\n")
        multi = wd / "multi"
        run([CC, "-g", one, two, "-o", multi])
        result["refusals"]["conflicting-CUs"] = must_reject(
            lambda: record_dtype(multi, "Shared")
        )
        if cookbook:
            src = Path(cookbook).read_text()
            # Parse only the known example at the pinned published revision.
            assert hashlib.sha256(Path(cookbook).read_bytes()).hexdigest() == COOK_SHA
            pos = src.index("fwrite(&d, sizeof(Data), n, file);")
            a0 = src.rfind(".. code-block:: c", 0, pos)
            a1 = src.index("\nthe following Python", pos)
            block = src[a0:a1].split("\n", 1)[1]
            csrc = wd / "cookbook.c"
            csrc.write_text(textwrap.dedent(block).strip() + "\n")
            manual = np.dtype(
                dict(
                    names=["count", "avg", "scale"],
                    formats=["i4", "f8", "f4"],
                    offsets=[0, 8, 16],
                ),
                align=True,
            )
            for flags in [[], ["-fpack-struct=1"]]:
                image = compile(csrc, "cookbook", *flags)
                run([image], cwd=wd)
                data = (wd / "binary.dat").read_bytes()
                a = records(image, "_Data", data)
                df = pd.DataFrame(a)
                assert (
                    len(df) == 10
                    and a["count"].tolist() == list(range(10))
                    and a["avg"].tolist() == list(range(1, 11))
                    and a["scale"].tolist() == list(range(2, 12))
                )
                baseline = np.fromfile(wd / "binary.dat", dtype=manual)
                correct = (
                    baseline["count"].tolist() == list(range(10))
                    and baseline["avg"].tolist() == list(range(1, 11))
                    and baseline["scale"].tolist() == list(range(2, 12))
                )
                assert correct == (not flags)
                result["runs"].append(
                    {
                        "project": "pandas 2.2.3 original C cookbook",
                        "flags": flags,
                        "manual_rows": len(baseline),
                        "manual_all_correct": correct,
                        "derived_rows": len(df),
                        "derived_all_correct": True,
                        "dtype": dtype_desc(a.dtype),
                    }
                )
        return result


COOK_SHA = "ee185d1f02bd0b899fae4c3257ceb69619e80941ee3e8d5294d90e1d731c2066"
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cookbook")
    p.add_argument("--pahole")
    print(json.dumps(checks(**vars(p.parse_args())), indent=2))
