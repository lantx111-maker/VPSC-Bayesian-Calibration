"""Independent four-state delayed-acceptance check prepared for the review release."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "VPSC-GUI-main" / "src"))
from vpsc_opt.inference import da_probabilities


def check_four_state():
    target = np.array([0.05, 0.15, 0.50, 0.30])
    surrogate = np.array([0.30, 0.10, 0.25, 0.35])
    proposal = np.array([
        [0.10, 0.40, 0.30, 0.20],
        [0.20, 0.10, 0.15, 0.55],
        [0.10, 0.30, 0.20, 0.40],
        [0.45, 0.10, 0.25, 0.20],
    ])
    np.testing.assert_allclose(proposal.sum(axis=1), 1.0, rtol=0, atol=1e-15)
    assert np.all(proposal > 0) and not np.allclose(proposal, proposal.T)
    log_target, log_surrogate, log_proposal = map(np.log, (target, surrogate, proposal))
    kernel = np.zeros_like(proposal)
    for i in range(len(target)):
        for j in range(len(target)):
            if i == j:
                continue
            stage_one, stage_two = da_probabilities(
                log_target[i], log_target[j], log_surrogate[i], log_surrogate[j],
                log_proposal[i, j], log_proposal[j, i]
            )
            kernel[i, j] = proposal[i, j] * stage_one * stage_two
        kernel[i, i] = 1.0 - kernel[i].sum()
    flow = target[:, None] * kernel
    return {
        "detailed_balance_residual": float(np.max(np.abs(flow - flow.T))),
        "stationarity_residual": float(np.max(np.abs(target @ kernel - target))),
    }


def test_four_state():
    assert max(check_four_state().values()) < 1e-14


if __name__ == "__main__":
    residuals = check_four_state()
    assert max(residuals.values()) < 1e-14
    print(json.dumps(residuals, indent=2))
