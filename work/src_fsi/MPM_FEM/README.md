# `work/src_fsi/MPM_FEM/` — Partitioned MPM-FEM FSI

`MPMFEMBlockFSI` couples a two-phase stabilized FEM fluid (`StabilizedFEM`,
liquid/gas on the background mesh) with an implicit MPM solid
(`ImplicitSolidMPM`) on the same background grid. The coupling is partitioned
and strong: in every time step the two sub-solvers are iterated in a block
Gauss-Seidel loop until the fluid and solid velocities agree on the interface
nodes.

- Fluid side: the solid interface velocity is imposed as a Dirichlet condition.
- Solid side: the fluid stress enters as a nodal force, plus an added-mass term.
- The interface velocity is relaxed with depth-two Anderson acceleration.

Each sub-solver keeps its own linear system: fluid `NS_` (FEM, 4 components)
and solid `SM_` (3 components). There is no monolithic matrix; compare the
[MPM-MPM FSI](../MPM_MPM/README.md) for the monolithic alternative.

## File Inventory

| File | Responsibility |
|------|----------------|
| `main.cpp` | Time-step order, solid transfers and motion, output and restart |
| `datain_para.cpp` | Coupled case parameters, grid/BC input for both phases, solid particles |
| `block_fsi.h` | `MPMFEMBlockFSI` coordinator and the `FSIFluid` / `FSISolid` overrides |
| `block_fsi.cpp` | Interface detection, block iteration, FSI force and added mass, solid overrides, Turek drag/lift |
| `bc_setting.cpp` | `FSIFluid` interface velocity BC (native and PETSc paths) |
| `../../../module/relaxation.h` / `.cpp` | Anderson (depth 1 and 2) and Aitken interface relaxation |

The sub-solvers are documented in the [fluid FEM](../../../module/fluid/FEM/README.md)
and [implicit solid](../../../module/solid/implicit/README.md) guides.

## Time Step

`main.cpp` advances each step in this order:

```text
fluid_.SetPFDomain()          // blend element density/viscosity from the liquid fraction nphi
solid_.MeshPointLinklist()
solid_.Particle2Node(ts)      // solid P2G, including solid volume fraction nvof
SolveFSISystem(ts)            // block iteration (below)
solid_.Node2Particle(ts)
solid_.MoveParticle()
output / restart every iout steps
```

The fluid is Eulerian: its liquid fraction is projected once at start-up by
`Particle2NodePhi()`, and no fluid particles move. The phase-field system `PF_`
is reserved and not advanced (see the fluid FEM guide).

## Block Iteration (`SolveFSISystem`)

```text
DetectFSIInterface()       // solid nphi = clamp(nvof / nvol, 0, 1); interface nodes: nphi > phi_cut
UpdateFSIInterfaceBC()     // initial interface velocity = solid step-start nodal velocity
force a PC rebuild of NS_ and SM_
for block_it = 0 .. max_block_iter
    fluid_.SolveNS(ts)                      // n+1 iterate only; nvel/npres stay at level n
    CalFSIForce()                           // added mass and fluid stress force on the solid
    solid_.SolveSolid(ts)                   // Newton with the FSISolid overrides
    v_s = solid endpoint velocity from the displacement increment
    AndersonRelaxationM2(...)             // update the imposed interface velocity
    residual of v_s - v_f on the interface; converged or accepted -> break
    block_it == max_block_iter and not accepted -> MPI_Abort
fluid_.CommitNodalSolution()                // naccel, nvel, npres <- n+1, once per step
```

The interface residual compares `v_s` with the fluid iterate `fluid_.nvel_k`.

### Fluid Side (`FSIFluid`)

`BCNRSet(ts)` applies the regular fluid BCs to the n+1 iterate, then sets
`nvel_k` at the interface nodes to the relaxed interface velocity `fsi_intf.fbc`. `BuildPetscBCList()` and
`BCResidualSet()` add the interface velocity components to the constrained
rows, so the PETSc and native paths treat them as Dirichlet values.

### FSI Force and Added Mass (`CalFSIForce`)

- Added mass: `added_mass[n] = sum over solid particles of sf_n * rhol * vol_p`.
- Fluid stress at `n + alpha_f` (blended from `nvel`/`npres` and `nvel_k`/`npres_k`):
  `sigma = mu (grad v + grad v^T) - p I`, with
  `mu` blended from `rmul`/`rmug` by `nphi`.
- The force is integrated over the fluid quadrature points with weight
  `cell volume / (npxye_x * npxye_y * npxye_z)`, multiplied by the solid `nphi` of
  the node, and set to zero where `nphi < phi_cut`.

### Solid Side (`FSISolid`)

| Override | Change to the implicit solid |
|----------|------------------------------|
| `ComputeNRLumpedMassMat` | adds `da_du * sf * rhol * vol_p` (added-mass tangent) |
| `ComputeExternalForce` | body force on `mass_p + vol_p * rhol` instead of `mass_p` |
| `AddInertialForceToRHS` | inertia with `nmass + added_mass`; subtracts `nfsi_force` |

The solid Newton loop itself is the shared one (`SolveNewton`, see the
[implicit core](../../../module/implicit/README.md)).

### Relaxation and Convergence

`AndersonRelaxationM1` uses the interface residual `R = v_s - v_bar`, where
`v_bar` is the currently imposed interface velocity:

```text
lambda = (dR . R) / (dR . dR)        dR = R_k - R_k-1, dbc-weighted, global sums
lambda = 0.5 on the first iteration
v_bar  = v_s - lambda * (v_s - v_s,old)
```

`AndersonRelaxationM2` is the active scheme. It uses the two latest residual
differences, `dR0 = R_k - R_k-1` and `dR1 = R_k-1 - R_k-2`:

```text
iteration 0:  lambda1 = 0.5, lambda2 = 0
iteration 1:  lambda1 = (dR0 . R) / (dR0 . dR0), lambda2 = 0      (as depth one)
iteration 2+: [lambda1 lambda2] solves the 2x2 least-squares system of dR0, dR1;
              falls back to the one-term secant when it is nearly singular
v_bar = v_s - lambda1 * (v_s - v_s,old) - lambda2 * (v_s,old - v_s,older)
```

`v_s,older` starts equal to `v_s,old`. Depth one (`AndersonRelaxationM1`)
could cycle near the 1e-7 tolerance and hit `max_block_iter` (beam runs MS1,
MS2, MS3); depth two passed the same step in 9 iterations.
`AndersonRelaxationM1` and `AitkenRelaxation` (coefficient clamped to
0.05..0.8) are kept in `block_fsi.cpp` as commented alternatives.

`CalFSIResidual` measures `v_s - v_f` on the interface nodes:
`rkr = sqrt(sum dr^2 dbc)` and `rms = sqrt(sum dr^2 dbc / n_intf)`, with the
relative value `rkr / r0r`, where `r0r` comes from `block_it == 0`.
The block loop stops when any of these holds:

- `rkr / r0r < tol_ref` (from `block_it == 1`);
- `rms < tol_abs`;
- stagnation: `block_it >= stag_min_iter`, the smallest `rms` of the step has
  not dropped by more than 5% in the last `stag_window` iterations, and
  `rms < stag_tol_factor * tol_abs`;
- `block_it == max_block_iter` and `rms < maxit_tol_factor * tol_abs`.

Near a steady state the interface residual does not decrease below a noise
floor of about 2e-7..2e-6 m/s; it wanders instead (beam MS2 step 1263: the
first fluid Newton residual stayed at 1.0..1.1e-3 for 50 block iterations).
The stagnation rule accepts such steps. An interface velocity error of 3e-7 m/s
over `dt = 1e-3` s is 3e-10 m of displacement.

Rank 0 prints `Block_converge: block_it  rkr/r0r  r0r  rms` for every accepted
step, preceded by `Block_stagnation_accept: block_it  rms` or
`Block_maxit_accept: block_it  rms` when a relaxed rule accepted it. Otherwise
failure at `max_block_iter` prints `Block iteration can not converge` and aborts.

| Parameter (`block_fsi.h`) | Value | Meaning |
|---------------------------|-------|---------|
| `max_block_iter` | 50 | last block iteration |
| `phi_cut` | 0.25 | interface node threshold on the solid volume fraction |
| `tol_ref` | 1e-3 | relative interface residual |
| `tol_abs` | 1e-7 | RMS interface velocity difference [m/s] |
| `stag_min_iter` | 10 | earliest block iteration accepted as stagnated |
| `stag_window` | 5 | iterations without a 5% drop of the best `rms` |
| `stag_tol_factor` | 3 | stagnated step accepted when `rms < 3 tol_abs` |
| `maxit_tol_factor` | 10 | at `max_block_iter` accepted when `rms < 10 tol_abs` |
| `relax_omega` | 0.1 | Aitken only |

## Linear Solvers

Both systems use the shared `CrsMat` path; see the
[shared solver guide](../../../module/solver/README.md).

- Fluid `NS_`: velocity/pressure Schur FieldSplit; velocity ASM/ILU(0), pressure BoomerAMG.
- Solid `SM_`: ASM with local ILU(1).

`SolveFSISystem()` forces a PC rebuild of both at the start of each time step.

## Input and Run

- Parameters: `data/generate/fsi/MPM_FEM/input.txt`. The blocks are:
  1. `solswitch rstflag nlstep`
  2. `ista iend iout`
  3. `dt mtol wfem.spec_rad sp.spec_rad`
  4. `xymin`, `xymax`, `xyelem`, `idimc`, `npxye`
  5. `sp.rho rhol rmul rhog rmug fs_height`
  6. the materials
  7. `bb`
- Data: build `makinput_fsi_mpm_fem` and `makdivide_fsi_mpm_fem`.
  - The grid file carries the grid, the solid BCs and the fluid BCs.
  - The point file carries the solid particles only. The fluid mesh data comes
    from `InitializeMeshData()`.
- Run from `build/` with the driver's `file.dat` in `build/work/src_fsi/MPM_FEM/`:
  `sh run.sh NP work/src_fsi/MPM_FEM`.
- Output: solid points via `OutputPointDataVTKHDF`; fluid mesh fields
  (velocity, pressure, phase) via `OutputMeshDataVTKHDF`.
- Restart: both phases write restart data at output steps when `rstflag` is 2 or 3.

`CalDragLiftCoeffForTurekCFD()` integrates the cylinder surface traction for the
Turek benchmark; its call in `SolveFSISystem()` is commented out.
