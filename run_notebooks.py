"""Execute the four notebooks in order and rebuild the comparison report."""
import argparse
from pathlib import Path
import os
import sys

from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec, KernelSpecManager
from nbclient import NotebookClient
import nbformat


class ProjectKernelSpecManager(KernelSpecManager):
    def get_kernel_spec(self, kernel_name):
        if kernel_name != "python3":
            return super().get_kernel_spec(kernel_name)
        return KernelSpec(argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                          display_name="Python 3", language="python")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-step", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    os.chdir(root)
    runtime = root / ".runtime"
    runtime.mkdir(exist_ok=True)
    os.environ.setdefault("JUPYTER_RUNTIME_DIR", str(runtime))
    os.environ.setdefault("MPLCONFIGDIR", str(runtime / "matplotlib"))
    os.environ.setdefault("IPYTHONDIR", str(runtime / "ipython"))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "2")
    paths = sorted((root / "notebooks").glob("0[1-4]_*.ipynb"))
    if len(paths) != 4:
        raise ValueError("Expected exactly four numbered notebooks.")
    for step, path in enumerate(paths, 1):
        if step < args.from_step:
            continue
        print(f"Running {path.name}", flush=True)
        notebook = nbformat.read(path, as_version=4)
        manager = KernelManager(kernel_name="python3", kernel_spec_manager=ProjectKernelSpecManager(),
                                connection_file=str(runtime / f"kernel-{os.getpid()}.json"))
        NotebookClient(notebook, km=manager, timeout=1200).execute(cwd=str(root), cleanup_kc=True)
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
    from src.evaluate import build_report

    print(build_report().relative_to(root).as_posix(), flush=True)


if __name__ == "__main__":
    main()
