from __future__ import annotations

import argparse
from collections.abc import Iterable


ORACLE_DIAGNOSTIC_ALGORITHMS: dict[str, str] = {
    "Ours-Kalman-GP-TS": (
        "uses the simulator's true AR(1) transition parameter, reward slopes, "
        "and observation-noise parameter"
    ),
    "Ours-Structured-GP-TS": (
        "uses the simulator's true structured-GP latent prior, reward decoder, "
        "and observation-noise parameter"
    ),
    "Ours-Periodic-GP-TS": (
        "uses the simulator's true periodic/slow GP kernel and observation-noise parameter"
    ),
}

FAIR_OURS_ALGORITHMS: set[str] = {
    "Ours-SpectralGPPVAE",
    "Ours-GaussianSpectralTS",
}
KNOWN_OURS_ALGORITHMS = set(ORACLE_DIAGNOSTIC_ALGORITHMS) | FAIR_OURS_ALGORITHMS

ORACLE_DIAGNOSTIC_HELP = (
    "Allow oracle/model-matched Ours diagnostics. These runs are not fair baseline comparisons."
)


def add_oracle_diagnostic_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--allow-oracle-diagnostic",
        action="store_true",
        help=ORACLE_DIAGNOSTIC_HELP,
    )


def require_not_oracle_algorithm(
    algorithm: str,
    *,
    allow_oracle_diagnostic: bool,
    context: str = "",
) -> None:
    reason = ORACLE_DIAGNOSTIC_ALGORITHMS.get(str(algorithm))
    if reason is None or allow_oracle_diagnostic:
        return

    where = f" in {context}" if context else ""
    raise RuntimeError(
        f"{algorithm}{where} is an oracle/model-matched diagnostic, not a fair baseline comparison: "
        f"{reason}. Pass --allow-oracle-diagnostic only for an explicitly labeled oracle sanity check."
    )


def require_no_oracle_algorithms(
    algorithms: Iterable[str],
    *,
    allow_oracle_diagnostic: bool,
    context: str = "",
) -> None:
    blocked = [(str(algorithm), ORACLE_DIAGNOSTIC_ALGORITHMS.get(str(algorithm))) for algorithm in algorithms]
    blocked = [(algorithm, reason) for algorithm, reason in blocked if reason is not None]
    if not blocked or allow_oracle_diagnostic:
        return

    where = f" in {context}" if context else ""
    details = "; ".join(f"{algorithm}: {reason}" for algorithm, reason in blocked)
    raise RuntimeError(
        f"Oracle/model-matched diagnostics are disabled by default{where}. "
        f"Blocked algorithms: {details}. Pass --allow-oracle-diagnostic only for an explicitly labeled "
        "oracle sanity check, never for a fair baseline comparison."
    )
