"""
Run the dataset generator with one Dr.Jit worker on the CPU.
This keeps the workaround that completed my run in one reusable command.
All command-line arguments are passed to generate_beam_dataset.py.
"""
from pathlib import Path
import runpy
import sys

import drjit as dr

dr.set_thread_count(1)
import mitsuba as mi  # noqa: E402

mi.set_variant("llvm_ad_mono_polarized")
"Set the backend and thread count before the generator imports Sionna."
target = Path(__file__).with_name("generate_beam_dataset.py")
sys.argv[0] = str(target)
runpy.run_path(str(target), run_name="__main__")
