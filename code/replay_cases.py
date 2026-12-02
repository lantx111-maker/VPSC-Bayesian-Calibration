"""Recompute the eleven nominal VPSC histories and compare against archived arrays."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from build_solvers import PRODUCTION, STUDY, compile_variant
from vpsc_opt.solver import VPSCRunner


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay(work, compiler, flags):
    spec = json.loads((STUDY / PRODUCTION / "verification/native_probe_inputs.json").read_text())
    decks = STUDY / "generating_inputs"
    deck_hashes = json.loads((decks / "input_hashes.json").read_text())
    expected_paths = {(item["material"], item["task"]["name"]) for item in spec["records"]}
    if len(spec["records"]) != 11 or {f"{m}/{p}" for m, p in expected_paths} != set(deck_hashes):
        raise ValueError("Expected eleven unique nominal material/loading-path pairs")
    executable = compile_variant("capacity512", work, compiler, flags)
    results = []
    for item in spec["records"]:
        material, task = item["material"], item["task"]
        path = f"{material}/{task['name']}"
        hashes = {name: digest(decks / path / name) for name in deck_hashes[path]}
        if hashes != item["input_sha256"] or hashes != deck_hashes[path]:
            raise ValueError(f"Input-deck fingerprint mismatch for {path}")
        expected_file = STUDY / item["expected_response"]
        if digest(expected_file) != item["expected_response_sha256"]:
            raise ValueError(f"Reference response fingerprint mismatch for {path}")
        runner = VPSCRunner(executable, spec["cases"][material], work / "runs" / material)
        actual = runner.evaluate(np.asarray(item["parameters"]), task)
        receipt = json.loads((Path(actual["run_dir"]) / "receipt.json").read_text())
        if receipt["input_sha256"] != hashes:
            raise ValueError(f"The solver received a different deck for {path}")
        identical = True
        with np.load(expected_file, allow_pickle=False) as reference:
            fields = sorted(reference.files)
            for field in fields:
                target = reference[field]
                if actual[field].shape != target.shape:
                    raise ValueError(f"Shape mismatch at {path}/{field}")
                np.testing.assert_allclose(actual[field], target, rtol=1e-10, atol=1e-12,
                                           equal_nan=False, err_msg=f"{path}/{field}")
                identical = identical and np.array_equal(actual[field], target)
        results.append({"case": path, "fields": fields, "array_equal": identical})
    return {"variant": "capacity512", "rtol": 1e-10, "atol": 1e-12, "histories": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Keep build files and results in a new directory")
    parser.add_argument("--compiler")
    parser.add_argument("--compiler-flag", action="append", default=[])
    args = parser.parse_args()
    if args.output is None:
        with TemporaryDirectory(prefix="vpsc-") as directory:
            report = replay(Path(directory), args.compiler, args.compiler_flag)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        report = replay(args.output.resolve(), args.compiler, args.compiler_flag)
        (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
