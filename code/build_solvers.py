"""Compile the VPSC variants used by the FCC, BCC and HCP drivers."""
import argparse
from pathlib import Path
import sys


STUDY = Path(__file__).resolve().parent / "study"
sys.path.insert(0, str(STUDY / "VPSC-GUI-main/src"))
from vpsc_opt.solver import build_solver


PRODUCTION = Path("output/CMS_Production_20261116")
BASELINE = Path("output/CMS_Manuscript_Style_20261116/tools")
VARIANTS = {
    "full16000": (BASELINE / "vpsc8_source", BASELINE / "vpsc8_macos_arm64"),
    "capacity512": (PRODUCTION / "native_capacity512_source", PRODUCTION / "native_capacity512_build"),
    "stressmix0p50": (PRODUCTION / "native_stressmix_0p50_source", PRODUCTION / "native_stressmix_0p50_build"),
    "stressmix0p75": (PRODUCTION / "native_stressmix_0p75_source", PRODUCTION / "native_stressmix_0p75_build"),
}


def compile_variant(name, output, compiler, flags):
    source, relative_build_dir = VARIANTS[name]
    destination = output / relative_build_dir
    destination.mkdir(parents=True, exist_ok=False)
    return build_solver(STUDY / source, destination, compiler=compiler, extra_flags=flags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY,
                        help="Root for the build directories (default: study/)")
    parser.add_argument("--compiler", help="GNU Fortran executable (default: FC or gfortran)")
    parser.add_argument("--compiler-flag", action="append", default=[])
    parser.add_argument("--variant", choices=VARIANTS, action="append",
                        help="Build only the named variant; repeat for several")
    args = parser.parse_args()
    for variant in args.variant or VARIANTS:
        print(compile_variant(variant, args.output.resolve(), args.compiler, args.compiler_flag))
