# N₂ dissociation in cc-pVDZ

Monit Sharma and Hoong Chuin Lau · Singapore Management University

This repository contains a classical spin-adapted density matrix renormalization group (DMRG) benchmark on the Quantum Advantage Tracker (QAT) nitrogen Hamiltonians. All 14 electrons and 28 spatial orbitals are active. Across nine bond lengths from 0.80 to 3.00 Å, the normalized energies of our saved singlet states are 9.54–18.84 µEh below the published HCI entries and 64.74–281.05 µEh below the published HI-VQE entries.

![Classical nitrogen dissociation curve and comparison with published QAT energies](benchmark/curve.png)

At the representative **3.00 Å** geometry, the finite-bond-dimension (`M = 6000`) variational energy is **−108.96150974729332 Eh**. Its margins are **13.55 µEh below HCI** and **281.05 µEh below HI-VQE**. The error relative to the exact ground state is unknown. [Numerical curve](benchmark/curve.csv) · [Original reference entries](benchmark/qat_entries.csv) · [Method and resource accounting](METHOD.md)

## Check the nine recorded results

From the repository root, run these commands with Python and NumPy. Once NumPy is installed the check runs offline.

```sh
python -m pip install numpy==2.4.6
python benchmark/verify.py
```

The verifier checks file hashes, transforms the full one- and two-electron integral tensors, compares two recorded evaluations of each state, checks its spin and particle count, and recomputes both margins. It prints nine rows and a final `PASS`. The original auditor and worker processes contracted the wavefunctions. The quick check reads their recorded energies.

## Recalculate a wavefunction

Use 64-bit Linux and Python 3.11. The driver starts with a new matrix product state and uses the published rotated Hamiltonian, orbital order and bond-dimension schedule. Choose a new output directory on a drive with working space for tensors. The original 3.00 Å continuation peaked at 57.71 GiB RSS, and its retained scratch directory was about 23 GiB. Allow additional memory and disk for intermediates.

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8 python benchmark/run_dmrg.py R3-00 --threads 8 --stack-gib 48 --output work/R3-00
```

Replace `R3-00` with any directory name under [runs](benchmark/runs) and select a new output path to run another geometry. For a smaller calculation, add `--max-m 250`. The result file reports the normalized energy, its difference from the archived value, the spin, electron count, wall time and peak memory. A fresh optimization can reach a different finite-`M` state. The archived wavefunction tensors are held separately. [Method and checkpoint replay](METHOD.md)

## Citation and reuse

Sharma, M., & Lau, H. C. (2026). *N₂ dissociation in cc-pVDZ: nine-geometry CAS(14e,28o) variational benchmark* (Version 1.0.0) [Dataset]. Zenodo. [DOI 10.5281/zenodo.24763156](https://doi.org/10.5281/zenodo.24763156)

Please cite both authors and credit the original QAT contributors when reusing their Hamiltonians or comparison results. [Citation metadata](CITATION.cff) · [Licenses and third-party attribution](NOTICE.md)
