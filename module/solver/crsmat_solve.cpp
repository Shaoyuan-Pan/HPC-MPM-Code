#include "module/solver/crsmat.h"

#include <petsc.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "module/dataset.h"
#include "module/material_point.h"
#include "module/mesh.h"
#include "module/mpi_data.h"
#include "module/solver/native_solver.h"

int CrsMat::SolveSystem(int NR_it, int istep) {

    int iter;
    if (this->use_petsc) {
        this->AssemblePetscMat();
        iter = this->SolveWithPetsc(NR_it, istep);
    } else {
        this->BuildDiagonalPreconditioner();
        iter = GPBiCGAR(*this);
    }

    return iter;
}

void CrsMat::BuildActiveRowMask() {
    const ControlMesh &cmesh = this->grid_.cmesh;
    const RunParams &params = this->params_;

    this->active_row_mask.assign(cmesh.nodec, 1);
    if (this->FEM_flag) return;

    std::vector<int> local_row_active(cmesh.nodec, 0);
    for (int nid = 0; nid < cmesh.nodec; ++nid) { local_row_active[nid] = this->owner_->nmass[nid] > params.mtol ? 1 : 0; }

    NodeVarComm(this->grid_.part, local_row_active, 0);

    for (int nid = 0; nid < cmesh.nodec; ++nid) { this->active_row_mask[nid] = (local_row_active[nid] > 0) ? 1 : 0; }

    return;
}

void CrsMat::AssemblePetscMat() { this->owner_->AssemblePetscMat(*this); }

bool CrsMat::CooPatternChanged() {
    PetscObjectId id;
    PetscObjectGetId(reinterpret_cast<PetscObject>(this->petsc_mat), &id);
    const bool same_matrix = id == this->coo_mat_id_ && this->coo_nmat_ == this->nmat;
    // FEM rows are always all active: the pattern changes only with the matrix, identically on every rank.
    if (this->FEM_flag) return !same_matrix;

    int local_changed = (!same_matrix || this->coo_mask_ != this->active_row_mask) ? 1 : 0;
    int global_changed = 0;
    MPI_Allreduce(&local_changed, &global_changed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    return global_changed != 0;
}

void CrsMat::RegisterCooPattern() {
    const int nodec = this->grid_.cmesh.nodec;
    const int nd = this->ndof;

    PetscObjectGetId(reinterpret_cast<PetscObject>(this->petsc_mat), &this->coo_mat_id_);
    this->coo_nmat_ = this->nmat;
    this->coo_mask_ = this->active_row_mask;
    this->coo_rows_.clear();
    this->coo_diag_rows_.clear();

    PetscCount n = 0;
    for (int i = 0; i < nodec; ++i) {
        if (!this->FEM_flag && this->active_row_mask[i] == 0) continue;
        this->coo_rows_.push_back(i);
        n += static_cast<PetscCount>(this->matrow[i + 1] - this->matrow[i]) * nd * nd;
    }
    if (!this->FEM_flag) {
        for (int k = 0; k < this->local_node; ++k) {
            const int i = this->owned_natural_ids[k];
            if (this->active_row_mask[i] == 0) this->coo_diag_rows_.push_back(i);
        }
    }
    n += static_cast<PetscCount>(this->coo_diag_rows_.size()) * nd;

    // Entry order must match the value fill in MaterialPoint::AssemblePetscMat.
    std::vector<PetscInt> coo_i(n), coo_j(n);
    PetscCount k = 0;
    for (int i : this->coo_rows_) {
        for (int row_var = 0; row_var < nd; ++row_var) {
            const PetscInt gi = this->natural_var_gids[i + row_var * nodec];
            for (int j = this->matrow[i]; j < this->matrow[i + 1]; ++j) {
                const int c = this->matcolid[j];
                for (int col_var = 0; col_var < nd; ++col_var) {
                    coo_i[k] = gi;
                    coo_j[k] = this->natural_var_gids[c + col_var * nodec];
                    ++k;
                }
            }
        }
    }
    for (int i : this->coo_diag_rows_) {
        for (int var = 0; var < nd; ++var) {
            coo_i[k] = coo_j[k] = this->natural_var_gids[i + var * nodec];
            ++k;
        }
    }

    PetscCallAbort(MPI_COMM_WORLD, MatSetPreallocationCOO(this->petsc_mat, n, coo_i.data(), coo_j.data()));
    // MatZeroRowsColumns must keep the registered pattern; any entry outside it is a bug.
    MatSetOption(this->petsc_mat, MAT_KEEP_NONZERO_PATTERN, PETSC_TRUE);
    MatSetOption(this->petsc_mat, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_TRUE);
    this->coo_vals_.assign(static_cast<size_t>(n), 0.0);

    return;
}

void MaterialPoint::AssemblePetscMat(CrsMat &mat) {
    mat.BuildActiveRowMask();
    if (mat.CooPatternChanged()) { mat.RegisterCooPattern(); }

    const int nd = mat.ndof;
    size_t k = 0;
    for (int i : mat.coo_rows_) {
        for (int row_var = 0; row_var < nd; ++row_var) {
            for (int j = mat.matrow[i]; j < mat.matrow[i + 1]; ++j) {
                for (int col_var = 0; col_var < nd; ++col_var) {
                    mat.coo_vals_[k++] = mat.amat[j + mat.block_id[row_var * nd + col_var]];
                }
            }
        }
    }
    for (size_t r = 0; r < mat.coo_diag_rows_.size() * nd; ++r) { mat.coo_vals_[k++] = 0.0; }

    // Replaces every registered entry; ghost-row parts are summed on the owning rank.
    PetscCallAbort(MPI_COMM_WORLD, MatSetValuesCOO(mat.petsc_mat, mat.coo_vals_.data(), INSERT_VALUES));

    return;
}

void CrsMat::BuildPetscBCList() {
    this->petsc_bc_gids.clear();

    this->owner_->BuildPetscBCList(*this);

    std::sort(this->petsc_bc_gids.begin(), this->petsc_bc_gids.end());
    this->petsc_bc_gids.erase(std::unique(this->petsc_bc_gids.begin(), this->petsc_bc_gids.end()), this->petsc_bc_gids.end());

    return;
}

void CrsMat::SetPetscVector(Vec vec, const std::vector<double> &values) {
    const ControlMesh &cmesh = this->grid_.cmesh;

    VecZeroEntries(vec);

    size_t buf_size = static_cast<size_t>(this->local_node) * this->ndof;
    this->petsc_indices_buf.resize(buf_size);
    this->petsc_values_buf.resize(buf_size);

    size_t idx = 0;
    for (int i = 0; i < this->local_node; ++i) {
        const int natural_id = this->owned_natural_ids[i];
        for (int var = 0; var < this->ndof; ++var) {
            this->petsc_indices_buf[idx] = this->NaturalNodeVarToPetscLocalScalar(natural_id, var);
            this->petsc_values_buf[idx] = values[natural_id + var * cmesh.nodec];
            ++idx;
        }
    }

    VecSetValuesLocal(vec, static_cast<PetscInt>(buf_size), this->petsc_indices_buf.data(), this->petsc_values_buf.data(),
                      INSERT_VALUES);
    VecAssemblyBegin(vec);
    VecAssemblyEnd(vec);

    return;
}

int CrsMat::SolveWithPetsc(int NR_it, int istep) {
    const ControlMesh &cmesh = this->grid_.cmesh;

    this->BuildPetscBCList();
    this->SetPetscVector(this->petsc_b, this->b_rhs);
    // Prescribed values for elimination: zero for MPM corrections, current solution for FEM.
    this->SetPetscVector(this->petsc_x, this->x_lhs);

    std::vector<PetscInt> fixed_gids = this->petsc_bc_gids;
    if (!this->FEM_flag) {
        for (int i = 0; i < this->local_node; ++i) {
            const int natural_id = this->owned_natural_ids[i];
            if (this->active_row_mask[natural_id] != 0) continue;
            for (int var = 0; var < this->ndof; ++var) {
                fixed_gids.push_back(this->natural_var_gids[natural_id + var * cmesh.nodec]);
            }
        }
        std::sort(fixed_gids.begin(), fixed_gids.end());
        fixed_gids.erase(std::unique(fixed_gids.begin(), fixed_gids.end()), fixed_gids.end());
    }

    // Collective even when this rank has no fixed rows.
    MatZeroRowsColumns(this->petsc_mat, static_cast<PetscInt>(fixed_gids.size()),
                       fixed_gids.empty() ? nullptr : fixed_gids.data(), 1.0e0, this->petsc_x, this->petsc_b);

    if (!this->FEM_flag) {
        PetscCallAbort(MPI_COMM_WORLD, this->SolveReducedSystem(this->petsc_mat, this->petsc_b, this->petsc_x, NR_it, istep));
    } else {
        // Start each correction from zero.
        KSPSetInitialGuessNonzero(this->ksp, PETSC_FALSE);
        VecZeroEntries(this->petsc_x);

        PC pc;
        KSPGetPC(this->ksp, &pc);
        const bool need_rebuild = this->NeedsPreconditionerRebuild(NR_it, istep);
        if (need_rebuild) {
            PetscBool is_fieldsplit;
            PetscObjectTypeCompare((PetscObject)pc, PCFIELDSPLIT, &is_fieldsplit);
            if (!is_fieldsplit) { PCReset(pc); }
            KSPSetOperators(this->ksp, this->petsc_mat, this->petsc_mat);
            if (!is_fieldsplit) { this->ConfigurePreconditioner(pc); }
            PCSetReusePreconditioner(pc, PETSC_FALSE);
        } else {
            KSPSetOperators(this->ksp, this->petsc_mat, this->petsc_mat);
            PCSetReusePreconditioner(pc, PETSC_TRUE);
        }
        this->SetNewtonLinearTolerances(NR_it, this->FreeRowRHSNorm(fixed_gids));
        PetscCallAbort(MPI_COMM_WORLD, KSPSolve(this->ksp, this->petsc_b, this->petsc_x));
        this->RestoreNewtonLinearTolerances();
    }

    PetscInt its;
    KSPGetIterationNumber(this->ksp, &its);

    KSPConvergedReason reason;
    KSPGetConvergedReason(this->ksp, &reason);
    if (reason < 0 && myrank == 0) { std::cout << "PETSc KSP diverged, reason: " << reason << "\n"; }

    this->RecoverSolution();

    // If KSP iterations grew by more than 2x compared with the previous step,
    // force a rebuild on the next step.  This applies to both fluid and solid.
    if (this->rebuild_on_iteration_growth && this->prev_ksp_its_ >= 0 && static_cast<double>(its) > this->prev_ksp_its_ * 2.0) {
        this->force_rebuild_next_ = true;
    }
    this->prev_ksp_its_ = static_cast<int>(its);

    return static_cast<int>(its);
}

void CrsMat::SetNewtonLinearTolerances(int NR_it, double rhs_norm) {
    this->newton_tol_saved_ = false;
    if (NR_it == 0) {
        this->rhs0_norm_ = rhs_norm;
        return;
    }

    PetscInt max_it;
    KSPGetTolerances(this->ksp, &this->saved_rtol_, &this->saved_atol_, &this->saved_dtol_, &max_it);
    this->newton_tol_saved_ = true;

    const double rtol = std::max(static_cast<double>(this->saved_rtol_), 1.0e-4);
    const double atol = std::max(static_cast<double>(this->saved_atol_), std::min(1.0e-8 * this->rhs0_norm_, 1.0e-2 * rhs_norm));
    KSPSetTolerances(this->ksp, rtol, atol, PETSC_UNLIMITED, PETSC_CURRENT);

    return;
}

void CrsMat::RestoreNewtonLinearTolerances() {
    if (!this->newton_tol_saved_) return;
    KSPSetTolerances(this->ksp, this->saved_rtol_, this->saved_atol_, this->saved_dtol_, PETSC_CURRENT);
    this->newton_tol_saved_ = false;

    return;
}

double CrsMat::FreeRowRHSNorm(const std::vector<PetscInt> &fixed_gids) const {
    PetscInt lo, hi;
    VecGetOwnershipRange(this->petsc_b, &lo, &hi);
    const PetscScalar *b;
    VecGetArrayRead(this->petsc_b, &b);
    double local_sum = 0.0;
    for (PetscInt row = lo; row < hi; ++row) {
        if (std::binary_search(fixed_gids.begin(), fixed_gids.end(), row)) continue;
        local_sum += PetscRealPart(b[row - lo] * PetscConj(b[row - lo]));
    }
    VecRestoreArrayRead(this->petsc_b, &b);
    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return std::sqrt(global_sum);
}

bool CrsMat::NeedsPreconditionerRebuild(int NR_it, int istep) {
    const bool force_rebuild = this->force_rebuild_next_;
    this->force_rebuild_next_ = false;
    if (NR_it > 0 && !force_rebuild) return false;
    return force_rebuild || (this->rebuild_freq > 0 && istep % this->rebuild_freq == 0);
}

void CrsMat::ResetReducedSystem() {
    if (this->reduced_active_is_) { ISDestroy(&this->reduced_active_is_); }
    if (this->reduced_matrix_) { MatDestroy(&this->reduced_matrix_); }
    this->retained_dof_gids_.clear();
}

PetscErrorCode CrsMat::BuildReducedDofMap(Mat a, Vec b, bool &changed) {
    PetscFunctionBeginUser;
    PetscInt lo, hi;
    PetscCall(MatGetOwnershipRange(a, &lo, &hi));
    const PetscScalar *rhs;
    PetscCall(VecGetArrayRead(b, &rhs));
    std::vector<PetscInt> retained;
    for (PetscInt row = lo; row < hi; ++row) {
        PetscInt count;
        const PetscInt *columns;
        const PetscScalar *values;
        PetscCall(MatGetRow(a, row, &count, &columns, &values));
        // Remove only equations enforcing an exactly zero solution: unit diagonal, zero off-diagonals, zero RHS.
        // Zeroed rows keep their explicit zeros (MAT_KEEP_NONZERO_PATTERN), so check values, not the entry count.
        bool zero_increment = rhs[row - lo] == PetscScalar(0.0);
        for (PetscInt k = 0; k < count && zero_increment; ++k) {
            zero_increment = values[k] == (columns[k] == row ? PetscScalar(1.0) : PetscScalar(0.0));
        }
        if (!zero_increment) { retained.push_back(row); }
        PetscCall(MatRestoreRow(a, row, &count, &columns, &values));
    }
    PetscCall(VecRestoreArrayRead(b, &rhs));

    int local_changed = !this->reduced_active_is_ || retained != this->retained_dof_gids_;
    int global_changed;
    PetscCallMPI(MPI_Allreduce(&local_changed, &global_changed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD));
    changed = global_changed != 0;
    if (changed) {
        if (this->reduced_active_is_) { PetscCall(ISDestroy(&this->reduced_active_is_)); }
        this->retained_dof_gids_.swap(retained);
        PetscCall(ISCreateGeneral(MPI_COMM_WORLD, this->retained_dof_gids_.size(), this->retained_dof_gids_.data(),
                                  PETSC_COPY_VALUES, &this->reduced_active_is_));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode CrsMat::SolveReducedSystem(Mat a, Vec b, Vec x, int NR_it, int istep) {

    PetscFunctionBeginUser;
    bool layout_changed;
    PetscCall(this->BuildReducedDofMap(a, b, layout_changed));
    const bool scheduled_rebuild = this->NeedsPreconditionerRebuild(NR_it, istep);
    const bool rebuild = layout_changed || !this->reduced_matrix_ || scheduled_rebuild;
    if (this->reduced_matrix_) { PetscCall(MatDestroy(&this->reduced_matrix_)); }
    PetscCall(MatCreateSubMatrix(a, this->reduced_active_is_, this->reduced_active_is_, MAT_INITIAL_MATRIX,
                                 &this->reduced_matrix_));
    PetscCall(MatEliminateZeros(this->reduced_matrix_, PETSC_TRUE));
    Vec reduced_rhs, reduced_x;
    PetscCall(VecGetSubVector(b, this->reduced_active_is_, &reduced_rhs));
    PetscCall(MatCreateVecs(this->reduced_matrix_, &reduced_x, nullptr));
    PetscCall(VecZeroEntries(reduced_x));

    if (rebuild) {
        PetscReal rtol, atol, dtol;
        PetscInt max_it;
        const char *old_type, *old_prefix;
        PetscCall(KSPGetTolerances(this->ksp, &rtol, &atol, &dtol, &max_it));
        PetscCall(KSPGetType(this->ksp, &old_type));
        PetscCall(KSPGetOptionsPrefix(this->ksp, &old_prefix));
        const std::string type = old_type ? old_type : KSPFGMRES;
        const std::string prefix = old_prefix ? old_prefix : "";
        const bool gmres_family = type == KSPFGMRES || type == KSPGMRES;
        PetscInt restart = 0;
        if (gmres_family) { PetscCall(KSPGMRESGetRestart(this->ksp, &restart)); }
        PetscCall(KSPDestroy(&this->ksp));
        PetscCall(KSPCreate(MPI_COMM_WORLD, &this->ksp));
        PetscCall(KSPSetType(this->ksp, type.c_str()));
        PetscCall(KSPSetOptionsPrefix(this->ksp, prefix.c_str()));
        PetscCall(KSPSetTolerances(this->ksp, rtol, atol, dtol, max_it));
        if (gmres_family) { PetscCall(KSPGMRESSetRestart(this->ksp, restart)); }
        PetscCall(this->ConfigureReducedPreconditioner());
    } else {
        // Same layout within the step: keep the step-start numerical PC; Krylov uses the current operator.
        PetscCall(KSPSetOperators(this->ksp, this->reduced_matrix_, this->reduced_matrix_));
        PetscCall(KSPSetReusePreconditioner(this->ksp, PETSC_TRUE));
    }
    PetscCall(KSPSetInitialGuessNonzero(this->ksp, PETSC_FALSE));
    PetscReal reduced_rhs_norm;
    PetscCall(VecNorm(reduced_rhs, NORM_2, &reduced_rhs_norm));
    this->SetNewtonLinearTolerances(NR_it, reduced_rhs_norm);
    PetscCall(KSPSolve(this->ksp, reduced_rhs, reduced_x));
    this->RestoreNewtonLinearTolerances();
    PetscCall(VecRestoreSubVector(b, this->reduced_active_is_, &reduced_rhs));

    // Keep the full vector/scatter layout, including ghost control points.
    PetscCall(VecZeroEntries(x));
    Vec retained_x;
    PetscCall(VecGetSubVector(x, this->reduced_active_is_, &retained_x));
    PetscCall(VecCopy(reduced_x, retained_x));
    PetscCall(VecRestoreSubVector(x, this->reduced_active_is_, &retained_x));
    PetscCall(VecDestroy(&reduced_x));

    PetscFunctionReturn(PETSC_SUCCESS);
}

void CrsMat::ConfigurePreconditioner(PC pc) {

    this->field_splits.clear();
    this->owner_->ConfigurePreconditioner(*this, pc);
    if (this->HasReducedLayout()) {
        for (const auto &split : this->field_splits) {
            PetscCallAbort(MPI_COMM_WORLD, this->SetFieldSplitComponents(pc, split.name, split.components));
        }
    }

    return;
}

PetscErrorCode CrsMat::ConfigureReducedPreconditioner() {
    PetscFunctionBeginUser;
    PC pc;
    PetscInt active_count;
    PetscCall(KSPGetPC(this->ksp, &pc));
    PetscCall(MatGetSize(this->reduced_matrix_, &active_count, nullptr));
    if (active_count) {
        this->ConfigurePreconditioner(pc);
    } else {
        PetscCall(PCSetType(pc, PCNONE));
    }
    PetscCall(KSPSetOperators(this->ksp, this->reduced_matrix_, this->reduced_matrix_));
    PetscCall(KSPSetFromOptions(this->ksp));
    if (!active_count) { PetscCall(PCSetType(pc, PCNONE)); }
    PetscCall(KSPSetUp(this->ksp));
    if (active_count) { PetscCall(this->ConfigureNestedFieldSplits(this->ksp, this->field_splits)); }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode CrsMat::ConfigureNestedFieldSplits(KSP solver, const std::vector<FieldSplit> &splits) {
    PetscFunctionBeginUser;
    if (std::none_of(splits.begin(), splits.end(), [](const FieldSplit &split) { return !split.children.empty(); })) {
        PetscFunctionReturn(PETSC_SUCCESS);
    }
    PC pc;
    KSP *sub_solvers;
    PetscInt count;
    PetscCall(KSPGetPC(solver, &pc));
    PetscCall(PCFieldSplitGetSubKSP(pc, &count, &sub_solvers));
    PetscCheck(count == static_cast<PetscInt>(splits.size()), MPI_COMM_WORLD, PETSC_ERR_ARG_SIZ,
               "Physical field groups must match PETSc sub-solvers");
    for (PetscInt i = 0; i < count; ++i) {
        const auto &split = splits[i];
        if (split.children.empty()) continue;
        KSP inner = sub_solvers[i];
        PC inner_pc;
        PetscBool is_ksp;
        PetscCall(KSPGetPC(inner, &inner_pc));
        PetscCall(PetscObjectTypeCompare((PetscObject)inner_pc, PCKSP, &is_ksp));
        if (is_ksp) {
            Mat pmat;
            PetscCall(PCSetUseAmat(inner_pc, PETSC_FALSE));
            PetscCall(PCKSPGetKSP(inner_pc, &inner));
            PetscCall(KSPGetOperators(sub_solvers[i], nullptr, &pmat));
            PetscCall(KSPSetOperators(inner, pmat, pmat));
            PetscCall(KSPSetFromOptions(inner));
            PetscCall(KSPGetPC(inner, &inner_pc));
        }
        for (const auto &child : split.children) {
            PetscCall(this->SetFieldSplitComponents(inner_pc, child.name, child.components, split.components));
        }
        PetscCall(KSPSetUp(inner));
        PetscCall(this->ConfigureNestedFieldSplits(inner, split.children));
    }
    PetscCall(PetscFree(sub_solvers));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode CrsMat::SetFieldSplitComponents(PC pc, const char *name, const std::vector<int> &components,
                                               const std::vector<int> &parent_components) const {
    PetscFunctionBeginUser;
    const auto contains = [](const std::vector<int> &fields, int component) {
        return std::find(fields.begin(), fields.end(), component) != fields.end();
    };
    PetscInt parent_count = 0;
    std::vector<PetscInt> indices;
    for (PetscInt original : this->retained_dof_gids_) {
        const int component = original % this->ndof;
        if (!parent_components.empty() && !contains(parent_components, component)) continue;
        if (contains(components, component)) { indices.push_back(parent_count); }
        ++parent_count;
    }
    PetscInt offset = 0;
    PetscCallMPI(MPI_Exscan(&parent_count, &offset, 1, MPIU_INT, MPI_SUM, MPI_COMM_WORLD));
    if (myrank == 0) { offset = 0; }
    for (PetscInt &index : indices) { index += offset; }
    IS field_is;
    PetscCall(ISCreateGeneral(MPI_COMM_WORLD, indices.size(), indices.data(), PETSC_COPY_VALUES, &field_is));
    PetscCall(PCFieldSplitSetIS(pc, name, field_is));
    PetscCall(ISDestroy(&field_is));
    PetscFunctionReturn(PETSC_SUCCESS);
}

void CrsMat::RecoverSolution() {
    const ControlMesh &cmesh = this->grid_.cmesh;

    // Gather only the nodec*this->ndof entries needed by this rank (owned + ghost),
    // instead of materialising the full global solution on every rank.
    VecScatterBegin(this->scatter_to_all, this->petsc_x, this->seq_x, INSERT_VALUES, SCATTER_FORWARD);
    VecScatterEnd(this->scatter_to_all, this->petsc_x, this->seq_x, INSERT_VALUES, SCATTER_FORWARD);

    const PetscScalar *seq_x_arr;
    VecGetArrayRead(this->seq_x, &seq_x_arr);
    std::copy(seq_x_arr, seq_x_arr + cmesh.nodec * this->ndof, this->x_lhs.begin());
    VecRestoreArrayRead(this->seq_x, &seq_x_arr);
}

void CrsMat::ExtractDiagonal() {
    const ControlMesh &cmesh = this->grid_.cmesh;

    for (int i = 0; i < cmesh.nodec; i++) {
        for (int j = this->matrow[i]; j < this->matrow[i + 1]; j++) {
            if (i == this->matcolid[j]) {
                for (int b = 0; b < this->num_block; b++) {
                    if (this->block_row[b] != this->block_col[b]) continue;
                    const int offset = cmesh.nodec * this->block_row[b];
                    this->adiag[i + offset] = this->amat[j + this->block_id[b]];
                }
                break;
            }
        }
    }

    std::vector<int> offsets(this->ndof);
    for (int n = 0; n < this->ndof; ++n) { offsets[n] = cmesh.nodec * n; }
    NodeVarComm(this->grid_.part, this->adiag, offsets);

    return;
}

void CrsMat::ComputeResidualNormSq(double &ref_tol, double &abs_tol) {
    const ControlMesh &cmesh = this->grid_.cmesh;
    const Partition &part = this->grid_.part;
    const RunParams &params = this->params_;

    const int var_size = int(this->x_lhs.size());

    std::vector<double> free_dof(var_size, 1.0);
    this->owner_->BCResidualSet(this->b_rhs);
    this->owner_->BCResidualSet(free_dof);

    double rtr = 0.0e0, active_dof = 0.0e0;
    for (int n = 0; n < var_size; n++) {
        if (free_dof[n] == 0.0) { continue; }
        int nid = n % cmesh.nodec;
        if (!this->FEM_flag) {
            if (this->owner_->nmass[nid] > params.mtol) {
                double r = this->b_rhs[n];
                rtr += r * r * part.dbc[n];
                active_dof += part.dbc[n];
            }
        } else {
            double r = this->b_rhs[n];
            rtr += r * r * part.dbc[n];
            active_dof += part.dbc[n];
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &rtr, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &active_dof, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    if (active_dof <= 0.0e0) {
        abs_tol = 0.0e0;
        ref_tol = 0.0e0;
    } else {
        abs_tol = std::sqrt(rtr / active_dof);
        ref_tol = std::sqrt(rtr);
    }

    return;
}

bool CrsMat::CheckNRConvergence(int NR_it, int NR_it_max, int solver_it, double &r0r) {

    double rkr, rtr_abs;
    this->ComputeResidualNormSq(rkr, rtr_abs);
    if (NR_it == 0) { r0r = rkr; }

    const double rtr_ref = (r0r > 1.0e-30) ? (rkr / r0r) : 0.0e0;

    // At least one correction is solved, so a small interface update in block FSI is not ignored.
    if (NR_it > 0 && (rtr_ref < 1.0e-6 || rtr_abs < 1.0e-11)) {
        if (myrank == 0) {
            std::cout << "NR_converge:" << std::setw(15) << NR_it << std::setw(15) << solver_it << std::setw(15)
                      << std::scientific << rtr_ref << std::setw(15) << r0r << std::setw(15) << rtr_abs << "\n";
        }
        return true;
    } else if (NR_it == NR_it_max) {
        if (myrank == 0) {
            std::cout << "NR_it:" << std::setw(15) << NR_it << "\n";
            std::cout << "NR can not converge" << "\n";
        }
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    return false;
}
