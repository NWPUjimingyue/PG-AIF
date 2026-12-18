"""Draws Figs. 3 to 10 into figures/pdf from results/ and figures/uavfd_results.json, and compiles the two schematic
figures (Figs. 1 and 2) from their TikZ sources when pdflatex is available."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pgaif"))

import runpy  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402


runpy.run_path(os.path.join(ROOT, "figures", "make_figures.py"), run_name="__main__")
tikz = os.path.join(ROOT, "figures", "tikz")
out = os.environ.get("PGAIF_FIGURES", os.path.join(ROOT, "figures", "pdf"))
os.makedirs(out, exist_ok=True)
if shutil.which("pdflatex"):
    for name, num in (("fig_framework", 1), ("fig_factor_graph", 2)):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", name + ".tex"], cwd=tikz,
                       stdout=subprocess.DEVNULL, check=True)
        shutil.copy(os.path.join(tikz, name + ".pdf"), os.path.join(out, name + ".pdf"))
        print(f"Fig. {num}: {os.path.join(out, name + '.pdf')}")
else:
    print("pdflatex not found: Figs. 1 and 2 are left as TikZ sources in figures/tikz")
