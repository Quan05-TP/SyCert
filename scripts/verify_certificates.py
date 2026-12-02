"""Offline verifier for all archived SyCert proof certificates (no SCIP or GPU required)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from sycert.proof_replay import sample_data, verify_certificate
from sycert.scip_policy import policy_replay

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPECTED_COUNT = 89


def load_npz_xy(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    with np.load(path, allow_pickle=False) as disk:
        if "X" in disk:
            X = disk["X"]
        else:
            cols = sorted(
                (k for k in disk.files if k.startswith("x") and k[1:].isdigit()),
                key=lambda k: int(k[1:]),
            )
            X = np.column_stack([disk[c] for c in cols])
        y = disk["y"]
    return sample_data(X, y)


def index_datasets(cert_root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for npz in sorted(cert_root.rglob("*.npz")):
        _, _, digest = load_npz_xy(npz)
        index[digest] = npz
    return index


def _verify_one(args: tuple[str, str, dict[str, str], bool]) -> tuple[bool, str, str]:
    bundle_str, root_str, dataset_paths, require_policy = args
    bundle_path = Path(bundle_str)
    rel = str(bundle_path.relative_to(Path(root_str)))
    with gzip.open(bundle_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    cert = payload.get("certificate", payload)
    actions = payload.get("actions")
    digest = cert["problem"]["data_sha256"]
    if digest not in dataset_paths:
        return False, rel, f"missing dataset for sha256={digest}"

    X, y, _ = load_npz_xy(Path(dataset_paths[digest]))
    has_policy = actions is not None and bool(cert.get("action_log_sha256"))
    if require_policy and not has_policy:
        return False, rel, "missing action transcript or action_log_sha256"

    if has_policy:
        # policy_replay internally verifies the full proof certificate and action transcript in one pass.
        res = policy_replay(actions, cert, X, y)
    else:
        res = verify_certificate(cert, X, y)

    if res.get("valid"):
        info = f"leaves={res.get('leaves')}, min_depth={cert['conclusion'].get('minimum_depth')}"
        return True, rel, info
    return False, rel, str(res.get("reason", "verification failed"))


def verify_all(
    cert_root: Path,
    *,
    expected_count: int = DEFAULT_EXPECTED_COUNT,
    require_policy: bool = True,
    workers: int = 1,
    verbose: bool = False,
) -> tuple[int, int]:
    t0 = time.perf_counter()
    datasets = {k: str(v) for k, v in index_datasets(cert_root).items()}
    bundles = sorted(cert_root.rglob("*.json.gz"))
    if not bundles:
        raise SystemExit(f"No .json.gz certificates found under {cert_root}")
    if expected_count > 0 and len(bundles) != expected_count:
        raise SystemExit(
            f"Expected {expected_count} archived certificates under {cert_root}, found {len(bundles)}"
        )

    tasks = [(str(b), str(cert_root), datasets, require_policy) for b in bundles]
    passed = 0
    failed = 0
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_verify_one, tasks))
    else:
        results = [_verify_one(t) for t in tasks]

    for ok, rel, info in results:
        if ok:
            passed += 1
            if verbose:
                print(f"OK   {rel} ({info})")
        else:
            failed += 1
            print(f"FAIL {rel}: {info}")

    elapsed = time.perf_counter() - t0
    print(f"Verified {passed}/{len(bundles)} certificates ({failed} failed) in {elapsed:.2f}s.")
    return passed, failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cert-dir",
        type=Path,
        default=REPO_ROOT / "certificates",
        help="Directory containing archived .json.gz proof bundles and matching .npz datasets.",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=DEFAULT_EXPECTED_COUNT,
        help="Expected certificate count (set 0 to disable inventory count check).",
    )
    parser.add_argument(
        "--allow-missing-policy",
        action="store_true",
        help="Allow verifying standalone proof bundles without an action transcript.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Number of worker processes for parallel offline replay.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Print status for each certificate.")
    args = parser.parse_args(argv)
    _, failed = verify_all(
        args.cert_dir,
        expected_count=args.expected_count,
        require_policy=not args.allow_missing_policy,
        workers=max(1, args.workers),
        verbose=args.verbose,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
