"""Verify the published Hamiltonian rotations, audit records and curve with NumPy."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_integrals(path):
    h = np.zeros((28, 28))
    g = np.zeros((28, 28, 28, 28))
    with path.open() as stream:
        header = ""
        for line in stream:
            header += line
            if "&END" in line.upper() or line.strip() == "/":
                break
        compact = "".join(header.upper().split())
        check(all(item in compact for item in ("NORB=28,", "NELEC=14,", "MS2=0,")), path.name)
        scalar = None
        for line in stream:
            if not line.strip():
                continue
            value, *indices = line.split()
            v = float(value.replace("D", "E"))
            p, q, r, s = (int(i)-1 for i in indices)
            if p == -1:
                scalar = v
            elif r == -1:
                h[p,q] = h[q,p] = v
            else:
                for i,j in [(p,q),(q,p)]:
                    for k,l in [(r,s),(s,r)]:
                        g[i,j,k,l] = g[k,l,i,j] = v
    check(scalar is not None, f"Missing constant in {path}")
    return h, g, scalar


def verify():
    def rows(name):
        with (ROOT/name).open(newline="") as stream:
            return list(csv.DictReader(stream))
    curve = rows("curve.csv")
    reference = {(r["hamiltonian"], r["method"]): float(r["energy_eh"]) for r in rows("qat_entries.csv")}
    summary = json.loads((ROOT/"audit.json").read_text())
    records = {r["R_angstrom"]: r for r in summary["geometries"]}
    grid = {0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 2.5, 3.0}
    check(len(curve) == 9 and set(records) == {float(r["R_angstrom"]) for r in curve} == grid, "Geometry grid")
    for row in curve:
        r = records[float(row["R_angstrom"])]
        tag = r["geom"][1:]
        run = ROOT/"runs"/r["geom"]
        audit_path = run/"audit.json"
        check(hashlib.sha256(audit_path.read_bytes()).hexdigest() == r["verify_sha256"], f"{tag} audit hash")
        audit = json.loads(audit_path.read_text())
        gate = audit["gate_1"]
        replay = audit["gate_2_3_4"]
        nat = json.loads((run/"progress.json").read_text())["stages"]["natural"]
        paths = [run/"qat.fcidump", run/Path(nat["fcidump"]).name, run/"u_from_qat.npz"]
        for file, key in zip(paths, ["qat_fcidump_sha256","run_fcidump_sha256","u_npz_sha256"]):
            check(hashlib.sha256(file.read_bytes()).hexdigest() == gate[key], f"{tag} hash of {file.name}")
        h, g, e = read_integrals(paths[0])
        hr, gr, er = read_integrals(paths[1])
        with np.load(paths[2]) as data:
            u = data["U_qat_to_run"]
        dg = np.einsum("pi,qj,rk,sl,pqrs->ijkl", u,u,u,u,g, optimize=True) - gr
        err = max(np.max(abs(u.T@u-np.eye(28))), np.max(abs(u.T@h@u-hr)), np.max(abs(dg)), abs(e-er))
        check(err < 1e-12, f"{tag} Hamiltonian rotation residual {err}")
        energy = float(row["project_eh"])
        worker = json.loads((run/"replay.json").read_text())
        check(audit["all_passed"] and worker["passed"] and abs(energy-worker["replay_energy_eh"]) < 1e-10
              and abs(energy-replay["replay_energy_eh"]) < 1e-10 and int(row["project_M"]) == replay["bond_dim"]
              and abs(replay["norm"]-1) < 1e-8 and abs(replay["s2"]) < 1e-5
              and abs(replay["n_elec_rdm1_trace"]-14) < 1e-8, f"{tag} energy or sector")
        instance = f"n2_{tag}_14e_28o"
        hci, hi = (reference[instance,method] for method in ["HCI","HI-VQE"])
        check(hci == float(row["hci_eh"]) and hi == float(row["hivqe_eh"]) and energy < min(hci,hi),
              f"{tag} QAT comparison")
        print(f"{row['R_angstrom']:>4} A   {energy:.10f} Eh   below HCI {(hci-energy)*1e6:6.2f} uEh"
              f"   below HI-VQE {(hi-energy)*1e6:6.2f} uEh")
    print("PASS: 9 Hamiltonian rotations, recorded energies and QAT comparisons")


if __name__ == "__main__":
    verify()
