"""Run pure-Python notebook cells in a fresh CPU process, for at most 300 seconds."""

from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", nargs="?", default="notebooks/00_GM80_V51_20.ipynb")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    notebook = (ROOT / args.notebook).resolve()
    if not notebook.is_relative_to(ROOT / "notebooks"):
        parser.error("Only notebooks/ may be executed; reference notebooks are read-only.")
    if not 1 <= args.timeout <= 300:
        parser.error("Local smoke timeout must be between 1 and 300 seconds.")
    if not args.child:
        env = dict(os.environ)
        env.update({
            "PYTHONUTF8": "1", "PYTHONHASHSEED": "42", "FORCE_CPU": "1",
            "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2", "S6E11_INSTALL_MISSING": "0",
            "S6E11_AUDIT_FORCE_CPU": "1", "S6E11_AUDIT_MODE": "smoke",
            "S6E11_AUDIT_DATA_DIR": str(ROOT / "smoke_inputs"),
            "S6E11_AUDIT_OUT_DIR": str(ROOT / "outputs/smoke" / ("smoke_" + notebook.stem)),
        })
        started = time.perf_counter()
        try:
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), str(notebook), "--child"],
                cwd=ROOT, env=env, timeout=args.timeout,
            )
        except subprocess.TimeoutExpired:
            print("SMOKE TIMEOUT: exceeded local budget", file=sys.stderr)
            return 124
        print(f"SMOKE PROCESS EXIT={result.returncode}; elapsed={time.perf_counter()-started:.3f}s")
        return result.returncode
    os.chdir(ROOT)
    contents = json.loads(notebook.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__", "__file__": str(notebook)}
    for index, cell in enumerate(contents["cells"]):
        if cell["cell_type"] == "code":
            print(f"Executing cell {index}", flush=True)
            exec(compile("".join(cell["source"]), f"{notebook.name}:cell{index}", "exec"), namespace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
