"""Build a task-local export plugin against the installed macOS QtiPlot/Qt4."""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def build(base, work):
    src = base / "opensource/source/qtiplot-0.9.8.9"
    pkg = base / "opensource-intel/packages"
    qt = pkg / "qt4-mac/opt/local/libexec/qt4"
    work.mkdir(parents=True, exist_ok=True)
    bundle = work / "QtiPlot.app"
    if not bundle.exists():
        subprocess.run(
            ["cp", "-Rc", base / "QtiPlot-OpenSource.app", bundle], check=True
        )
    local = bundle / "Contents"
    framework = local / "Frameworks"
    headers = work / "headers"
    headers.mkdir(exist_ok=True)
    for item in (qt / "Library/Frameworks").glob("*.framework"):
        link = headers / item.stem
        if not link.is_symlink():
            link.symlink_to(item / "Versions/4/Headers")
    cpp = work / "ExportLayers.cpp"
    shutil.copyfile(Path(__file__).with_name(cpp.name), cpp)
    subprocess.run(
        [
            qt / "bin/moc",
            cpp,
            "-o",
            work / "export.moc",
            "-I" + str(src / "qtiplot/src/core"),
        ],
        env=dict(os.environ, DYLD_LIBRARY_PATH=str(framework)),
        check=True,
    )
    includes = [
        headers,
        *headers.iterdir(),
        *(p for p in (src / "qtiplot/src").rglob("*") if p.is_dir()),
        src / "3rdparty/qwt/src",
        src / "3rdparty/qwtplot3d/include",
        pkg / "gsl/opt/local/include",
        pkg / "muparser/opt/local/include",
    ]
    mods = [
        "QtCore",
        "QtGui",
        "Qt3Support",
        "QtSvg",
        "QtNetwork",
        "QtXml",
        "QtSql",
        "QtOpenGL",
    ]
    plugin = local / "MacOS/plugins/PublicationLayers.so"
    plugin.parent.mkdir(exist_ok=True)
    subprocess.run(
        [
            "clang++",
            "-w",
            "-std=c++11",
            "-arch",
            "x86_64",
            "-DQT_SHARED",
            "-DQT_PLUGIN",
            "-DQT_NO_DEBUG",
            "-DQWT_DLL",
            "-DQT3_SUPPORT",
            "-Wl,-headerpad_max_install_names",
            "-bundle",
            "-bundle_loader",
            local / "MacOS/qtiplot",
            *["-I" + str(p) for p in includes],
            cpp,
            *[framework / (m + ".framework") / m for m in mods],
            "-o",
            plugin,
        ],
        check=True,
    )
    linked = subprocess.check_output(["otool", "-L", plugin], text=True)
    for m in mods:
        if "@loader_path/" + m + " " in linked:
            subprocess.run(
                [
                    "install_name_tool",
                    "-change",
                    "@loader_path/" + m,
                    "@executable_path/../Frameworks/" + m + ".framework/" + m,
                    plugin,
                ],
                check=True,
            )
    subprocess.run(["codesign", "-fs", "-", plugin], check=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
