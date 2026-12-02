# Method and evidence for the QAT variational entry

The representative instance is `n2_3-00_14e_28o`. The same procedure covers nine geometries. The public tracker repository supplies the Hartree–Fock cc-pVDZ integrals. The full problem has 14 electrons in 28 spatial orbitals. We target the total-spin singlet. Each run directory contains the source FCIDUMP, the rotated FCIDUMP, the transformation from QAT orbitals, and the orbital order used in the matrix product state. [Source Hamiltonians](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/tree/4d27f882d55028162206c4f12b5b6fc6a63868e7/data/variational-problems/hamiltonians/n2_ccpvdz)

## Hamiltonian and variational evidence

We rotated the integrals into D2h natural orbitals and used SU(2)-adapted block2 DMRG. The largest bond dimensions were 5000 at 0.80, 0.90 and 1.00 Å and 6000 at the other six distances. The per-geometry progress records give the orbital permutation, bond dimensions, sweeps and available discarded weights. The archived optimizations used warm starts for part of the curve. A zero-noise one-site polish completed the optimization. The standalone driver starts from a newly initialized matrix product state using the included final orbitals.

For every saved state the research team reloaded the tensors in a separate process and computed the Rayleigh quotient ⟨ψ|H|ψ⟩/⟨ψ|ψ⟩ against the rotated Hamiltonian. For a Hermitian Hamiltonian, this quotient is a variational upper bound within numerical precision. We also evaluated ⟨S²⟩ and the one-particle density matrix trace. Across the curve the largest worker–auditor replay difference was 2.84 × 10⁻¹⁴ Eh. This comparison quantifies reproducibility of the contraction. It does not estimate the error from finite bond dimension. Discarded-weight extrapolations in the records are diagnostics.

At 3.00 Å the largest two-electron tensor difference after applying the published transformation is 2.11 × 10⁻¹⁵ Eh. The saved state's energy is −108.96150974729332 Eh. The published HCI and HI-VQE values are −108.9614962 and −108.9612287 Eh respectively. Both comparisons use the same QAT Hamiltonian. [HCI submission](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/issues/188) · [HI-VQE submission](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/issues/115) · [Representative run](benchmark/runs/R3-00)

## Classical resources

The archived 3.00 Å continuation used ten CPU threads and a 48 GiB block2 stack on an Intel Xeon Gold 6154 system. The M = 5000 and 6000 stages took 2269 s and 3118 s. Polishing took 2073 s and the worker replay took 183 s, approximately 7643 s combined. The earlier M ≤ 4000 sweeps, orbital preparation and separate auditor replay are additional. Peak worker RSS was 57.71 GiB. The separate audit's contraction took approximately 303 s. The calculation used zero quantum shots. [Stage measurements](benchmark/runs/R3-00/progress.json) · [Worker replay](benchmark/runs/R3-00/replay.json) · [Audit record](benchmark/runs/R3-00/audit.json)

## Independent checkpoint contraction

The lightweight archive contains the integrals, rotations, schedules and numerical evidence. For an exact replay of the original state, obtain its block2 `scratch/` checkpoint from the authors. Put it inside the geometry directory, alongside `progress.json`. On Linux, after installing the dependencies, run:

```sh
python benchmark/replay_checkpoint.py --run-dir benchmark/runs/R3-00 --qat-fcidump benchmark/runs/R3-00/qat.fcidump --expected-qat-sha256 5c80d819ebedf73bfdc3c2a9c9507378aad82a15dd9b27096812194fee47e4fb --threads 8 --stack-gib 16 --output replay-3A.json
```

The script makes a temporary copy of the checkpoint. Set `TMPDIR` to a drive with enough space for it. For a new state, the standalone optimizer writes its own tensors and normalized energy. Public audit excerpts omit the original filesystem locations. The audit index includes separate SHA-256 values for the original records and the published excerpts.
