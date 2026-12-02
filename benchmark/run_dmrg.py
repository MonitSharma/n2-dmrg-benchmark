"""Optimize a fresh singlet MPS in the published natural-orbital basis (Linux)."""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from verify import read_integrals

RUNS = Path(__file__).resolve().parent / "runs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", choices=sorted(p.name for p in RUNS.iterdir() if p.is_dir()))
    parser.add_argument("--output", required=True, type=Path, help="A new directory for tensors and results")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--stack-gib", type=int, default=48)
    parser.add_argument("--max-m", type=int, help="Stop at a recorded bond dimension for a smaller run")
    args = parser.parse_args()
    run = RUNS / args.geometry
    progress = json.loads((run/"progress.json").read_text())
    target_energy = json.loads((run/"replay.json").read_text())["replay_energy_eh"]
    ladder = progress["ladder"]
    top = args.max_m or ladder[-1]["M"]
    if top not in {stage["M"] for stage in ladder} or min(args.threads, args.stack_gib) < 1:
        parser.error("Choose a recorded bond dimension and positive resource settings.")
    args.output.mkdir(parents=True, exist_ok=False)
    scratch = args.output/"scratch"
    scratch.mkdir()
    start = time.monotonic()
    nat = progress["stages"]["natural"]
    h, g, scalar = read_integrals(run/nat["fcidump"])
    order = progress["order"]
    driver = DMRGDriver(scratch=str(scratch.resolve()), clean_scratch=False, symm_type=SymmetryTypes.SU2,
                        n_threads=args.threads, stack_mem=args.stack_gib * 1024**3)
    driver.initialize_system(n_sites=28, n_elec=14, spin=0, orb_sym=[nat["orbsym"][i] for i in order])
    mpo = driver.get_qc_mpo(h1e=h[np.ix_(order,order)], g2e=g[np.ix_(order,order,order,order)],
                            ecore=scalar, iprint=0)
    ket = driver.get_random_mps(tag="KET", bond_dim=250, nroots=1)
    stages = []
    for stage in ladder:
        m, ns = stage["M"], stage["sweeps"]
        if m > top:
            break
        noise = ([1e-3]*2 + [1e-4]*4 + [1e-5]*4 + [0.0]*2 if m == 250
                 else ([1e-5]*max(0,ns-3) + [1e-6,0.0,0.0])[-ns:])
        thresholds = [1e-7]*ns if m == 250 else [1e-8]*(ns-1) + [1e-9]
        energy = driver.dmrg(mpo,ket,n_sweeps=ns,bond_dims=[m]*ns,noises=noise,thrds=thresholds,iprint=0)
        stages.append({"M":m,"sweep_energy_eh":float(energy),"elapsed_s":time.monotonic()-start})
        print(json.dumps(stages[-1]), flush=True)
    driver.dmrg(mpo,ket,n_sweeps=5,bond_dims=[top]*5,noises=[0.0]*5,thrds=[1e-9]*5,
                twosite_to_onesite=1,tol=0.0,iprint=0)
    norm = float(driver.expectation(ket,driver.get_identity_mpo(),ket))
    energy = float(driver.expectation(ket,mpo,ket))/norm
    spin = float(driver.expectation(ket,driver.get_spin_square_mpo(iprint=0),ket))/norm
    trace = float(np.trace(driver.get_1pdm(ket)))
    if not np.isfinite(energy) or abs(norm-1)>1e-8 or abs(spin)>1e-5 or abs(trace-14)>1e-8:
        raise ValueError(f"Energy or sector check failed: {energy=} {norm=} {spin=} {trace=}")
    result = {"geometry":args.geometry,"M":top,"threads":args.threads,"stack_gib":args.stack_gib,
              "energy_eh":energy,"archived_energy_eh":target_energy,"difference_eh":energy-target_energy,
              "norm":norm,"s2":spin,"electron_trace":trace,"wall_s":time.monotonic()-start,
              "peak_rss_gib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,"stages":stages}
    (args.output/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
