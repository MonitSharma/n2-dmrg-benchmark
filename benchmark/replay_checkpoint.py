"""Recompute the integrals, normalized energy and singlet diagnostics for a saved block2 checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyscf import ao2mo
from pyscf.tools import fcidump as pyscf_fcidump


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def read_fcidump(path: Path) -> tuple[int, np.ndarray, np.ndarray, float]:
    fd = pyscf_fcidump.read(str(path))
    norb = int(fd["NORB"])
    h1 = np.asarray(fd["H1"], dtype=np.float64)
    g2 = ao2mo.restore(1, np.asarray(fd["H2"], dtype=np.float64), norb)
    ecore = float(fd["ECORE"])
    return norb, h1, g2, ecore


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--qat-fcidump", type=Path, required=True)
    ap.add_argument("--expected-qat-sha256", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--stack-gib", type=float, default=16.0)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    t_all = time.time()
    run_dir = args.run_dir.resolve()
    prog = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
    rec_replay = json.loads((run_dir / "replay.json").read_text(encoding="utf-8"))
    nat = prog["stages"]["natural"]

    qat_sha = sha256_file(args.qat_fcidump)
    run_fcidump = run_dir / Path(nat["fcidump"]).name
    run_sha = sha256_file(run_fcidump)
    u_npz_path = run_dir / Path(nat["u_from_qat_npz"]).name
    u_sha = sha256_file(u_npz_path)

    # Gate 1: Full tensor equivalence U^T h1_qat U == h1_run, U g2_qat == g2_run
    n_q, h1_q, g2_q, ecore_q = read_fcidump(args.qat_fcidump)
    n_r, h1_r, g2_r, ecore_r = read_fcidump(run_fcidump)
    U = np.asarray(np.load(u_npz_path)["U_qat_to_run"], dtype=np.float64)
    orth_err = float(np.max(np.abs(U.T @ U - np.eye(U.shape[0]))))
    h1_rot = U.T @ h1_q @ U
    g2_rot = np.einsum("pi,qj,rk,sl,pqrs->ijkl", U, U, U, U, g2_q, optimize=True)
    max_dh1 = float(np.max(np.abs(h1_rot - h1_r)))
    max_dg2 = float(np.max(np.abs(g2_rot - g2_r)))
    d_ecore = abs(ecore_r - ecore_q)

    gate1_pass = (
        qat_sha == args.expected_qat_sha256
        and run_sha == nat["fcidump_sha256"]
        and u_sha == nat["u_from_qat_sha256"]
        and n_q == n_r == 28
        and orth_err < 1e-12
        and max_dh1 < 1e-12
        and max_dg2 < 1e-12
        and d_ecore < 1e-12
    )

    # Gate 2 & 3 & 4: Read-only copy of scratch MPS and independent replay
    src_scratch = run_dir / "scratch"
    assert src_scratch.is_dir(), f"Missing scratch dir: {src_scratch}"
    orbsym = [int(x) for x in np.load(run_dir / Path(nat["rotation"]).name)["orbsym"]]
    idx = [int(x) for x in prog["order"]]

    tmp_dir = Path(tempfile.mkdtemp(prefix="auditor_n2_m2_replay_"))
    try:
        ro_scratch = tmp_dir / "scratch"
        shutil.copytree(src_scratch, ro_scratch)

        t_rep = time.time()
        drv = DMRGDriver(
            scratch=str(ro_scratch),
            symm_type=SymmetryTypes.SU2,
            n_threads=args.threads,
            stack_mem=int(args.stack_gib * (1024**3)),
        )
        drv.initialize_system(n_sites=n_r, n_elec=14, spin=0, orb_sym=[orbsym[i] for i in idx])
        mpo = drv.get_qc_mpo(
            h1e=h1_r[np.ix_(idx, idx)],
            g2e=g2_r[np.ix_(idx, idx, idx, idx)],
            ecore=ecore_r,
            iprint=0,
        )
        ket = drv.load_mps(tag="KET")
        bond_dim = int(ket.info.bond_dim)
        e_num = float(drv.expectation(ket, mpo, ket))
        norm = float(drv.expectation(ket, drv.get_identity_mpo(), ket))
        e_replay = e_num / norm
        s2_mpo = drv.get_spin_square_mpo(iprint=0)
        s2_val = float(drv.expectation(ket, s2_mpo, ket) / norm)
        rdm1 = np.asarray(drv.get_1pdm(ket))
        n_elec_trace = float(np.trace(rdm1))
        replay_wall_s = time.time() - t_rep
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    delta_vs_polish = e_replay - float(prog["stages"]["polish"]["energy"])
    delta_vs_worker_replay = e_replay - float(rec_replay["replay_energy_eh"])
    gate3_pass = abs(delta_vs_polish) < 1e-8 and abs(delta_vs_worker_replay) < 1e-8 and abs(norm - 1.0) < 1e-8
    gate4_pass = abs(s2_val) < 1e-5 and abs(n_elec_trace - 14.0) < 1e-8

    report = {
        "schema_version": 1,
        "tool": "benchmark/replay_checkpoint.py",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "geometry_angstrom": prog["geometry_angstrom"],
        "gate_1": {
            "qat_fcidump_sha256": qat_sha,
            "qat_sha256_match": qat_sha == args.expected_qat_sha256,
            "run_fcidump_sha256": run_sha,
            "run_sha256_match": run_sha == nat["fcidump_sha256"],
            "u_npz_sha256": u_sha,
            "u_sha256_match": u_sha == nat["u_from_qat_sha256"],
            "orthogonality_err": orth_err,
            "max_dh1_eh": max_dh1,
            "max_dg2_eh": max_dg2,
            "d_ecore_eh": d_ecore,
            "passed": gate1_pass,
        },
        "gate_2_3_4": {
            "bond_dim": bond_dim,
            "replay_energy_eh": e_replay,
            "source_polish_energy_eh": float(prog["stages"]["polish"]["energy"]),
            "worker_replay_energy_eh": float(rec_replay["replay_energy_eh"]),
            "delta_vs_polish_eh": delta_vs_polish,
            "delta_vs_worker_replay_eh": delta_vs_worker_replay,
            "norm": norm,
            "s2": s2_val,
            "n_elec_rdm1_trace": n_elec_trace,
            "replay_wall_s": round(replay_wall_s, 2),
            "gate3_passed": gate3_pass,
            "gate4_passed": gate4_pass,
        },
        "peak_rss_gib": round(peak_rss_gib(), 3),
        "total_wall_s": round(time.time() - t_all, 2),
        "all_passed": bool(gate1_pass and gate3_pass and gate4_pass),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
