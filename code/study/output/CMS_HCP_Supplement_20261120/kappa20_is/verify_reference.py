"""Recompute the original acceptance gate and safeguard native working-file cleanup."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil

import numpy as np

from export_reference import validate_native_likelihood
from run_reference import HERE, HISTORICAL, OBSERVATION, diagnostics, digest, model_for, save_json
from vpsc_opt.cases import parameter_space
from vpsc_opt.likelihood import GaussianObservation


class LikelihoodReadback:
    def __init__(self):
        case = json.loads((HISTORICAL/"case.json").read_text())
        self.space = parameter_space(case)
        with np.load(OBSERVATION) as data:
            self.obs = GaussianObservation(data["values"],data["covariance"])
        self.L = np.linalg.cholesky(self.obs.covariance)


def readback(where):
    summary = json.loads((where/"reference_summary.json").read_text())
    protocol = json.loads((where/"protocol.json").read_text())
    receipt = json.loads((where/"extracted_result_receipt.json").read_text())
    assert protocol["stage"] == "reference"
    assert summary["status"] == "complete"
    assert receipt["qualified"]
    assert digest(OBSERVATION) == protocol["observation_sha256"]
    for file,expected in protocol["engine_sha256"].items():
        assert digest(HERE/file) == expected
    proposal_path = Path(protocol["proposal_path"])
    assert digest(proposal_path) == protocol["proposal_sha256"]
    proposal = model_for(proposal_path)

    for relative,expected in receipt["files"].items():
        assert digest(where/relative) == expected

    files = sorted(where.glob("batch_[0-9][0-9][0-9].npz"))
    batches = []
    for index,batch in enumerate(files):
        with np.load(batch) as result:
            data = dict(result)
        assert data["finished"].all()
        assert len(data["z"]) == protocol["batch_size"]
        rng = np.random.default_rng(protocol["seed"] + index*protocol["seed_batch_stride"])
        np.testing.assert_array_equal(proposal.sample(len(data["z"]),rng),data["z"])
        logq = proposal.logpdf(data["z"])
        logq = np.where(np.all(data["z"] == -1.0,axis=1),0.0,logq)
        np.testing.assert_allclose(data["logq"],logq,rtol=0,atol=2e-10)
        batches.append(data)

    fresh,z,lp,lq,w = diagnostics(batches)
    assert fresh["status"] == "complete"
    fields = ("n","ess","logZ","maximum_weight","independent_half_ess",
              "independent_half_mean_discrepancy_sigma","independent_half_logZ_difference")
    for field in fields:
        np.testing.assert_array_equal(fresh[field],summary[field])
    assert not np.any(np.isfinite(lp) & (w <= 0) & (lp > 50))
    with np.load(where/"reference_population.npz") as population:
        for name,data in {"z":z,"logp":lp,"logq":lq,"weights":w}.items():
            np.testing.assert_array_equal(data,population[name])
    with np.load(where/"extracted/native_calibration_vectors.npz") as extracted:
        np.testing.assert_array_equal(extracted["z"],z)
        np.testing.assert_array_equal(extracted["valid"],np.isfinite(lp))
        reconstructed = np.concatenate([data["vectors"] for data in batches])
        np.testing.assert_array_equal(extracted["full_native_vectors"],reconstructed)
        reread_likelihood_max_error = validate_native_likelihood(LikelihoodReadback(),z,lp,reconstructed)
    return {key:fresh[key] for key in fields} | {
        "all_result_hashes_match":True,"all_states_and_logq_reproduced_from_seed":True,
        "maximum_likelihood_readback_abs_error":reread_likelihood_max_error,
        "qualified":True,"result_receipt_sha256":digest(where/"extracted_result_receipt.json")}


def seal_attempts(working_root):
    assert working_root.exists() and not working_root.is_symlink()
    output = working_root.parent / (working_root.name+"_attempt_receipts.jsonl")
    temp = output.with_suffix(".new")
    n = 0
    with temp.open("w") as stream:
        for path in working_root.glob("*/receipt.json"):
            receipt = json.loads(path.read_text())
            assert Path(receipt["run_dir"]) == path.parent
            sha256 = digest(path)
            if receipt["success"]:
                assert digest(path.parent/"response.npz") == receipt["response_sha256"]
            stream.write(json.dumps({"relative_path":str(path.relative_to(working_root)),
                                    "receipt_sha256":sha256,"receipt":receipt},
                                    separators=(",",":"))+"\n")
            n += 1
    assert n > 0
    temp.replace(output)
    with output.open() as stream:
        assert sum(bool(json.loads(line)["receipt_sha256"]) for line in stream) == n
    return {"attempts":n,"receipt":str(output),"sha256":digest(output)}


def remove_native_work(where):
    names = ("native_work","native_work_stressmix0p50","native_work_stressmix0p75")
    scopes = [where, HERE/"development_baseline"]
    allowed_roots = {scope/name for scope in scopes for name in names}
    record = where/"native_work_cleanup.json"
    if record.exists():
        seal = json.loads(record.read_text())["roots"]
    else:
        roots = sorted(root for root in allowed_roots if root.exists())
        seal = {}
        for root in roots:
            assert not root.is_symlink()
            if any(root.glob("*/receipt.json")):
                seal[str(root)] = seal_attempts(root)
            else:
                assert not any(child.is_dir() for child in root.iterdir())
                seal[str(root)] = {"attempts":0,"receipt":None,"sha256":None}
        save_json(record,{"status":"receipts_preserved","roots":seal})
    for location,details in seal.items():
        root = Path(location)
        assert root in allowed_roots and not root.is_symlink()
        if details["attempts"]:
            assert digest(details["receipt"]) == details["sha256"]
    # Delete only this supplement's enumerated working roots.
    for location in seal:
        root = Path(location)
        if root.exists():
            shutil.rmtree(root)
    assert all(not Path(root).exists() for root in seal)
    save_json(record,{"status":"complete","native_work_removed":True,"roots":seal})
    return seal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="reference_v4")
    parser.add_argument("--delete-native-work", action="store_true")
    args = parser.parse_args()
    where = HERE/args.run
    assert where.resolve().parent == HERE
    result = readback(where)
    save_json(where/"independent_readback.json",result)
    print(json.dumps(json.loads((where/"independent_readback.json").read_text()),indent=2),flush=True)
    if args.delete_native_work:
        if not __debug__:
            raise SystemExit("Cleanup requires runtime verification")
        with (where/"process.lock").open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with (HERE/"development_baseline/process.lock").open("a+") as baseline:
                fcntl.flock(baseline,fcntl.LOCK_EX|fcntl.LOCK_NB)
                readback(where)
                print("Removed native work after acceptance and result readback:",
                      ", ".join(remove_native_work(where)),flush=True)


if __name__ == "__main__":
    main()
