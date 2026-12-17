/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2026 The Psi4 Developers.
 *
 * The copyrights for code used from other parties are included in
 * the corresponding files.
 *
 * This file is part of Psi4.
 *
 * Psi4 is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * Psi4 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License along
 * with Psi4; if not, write to the Free Software Foundation, Inc.,
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * @END LICENSE
 */

#include "cuESTMOInts.h"

#ifdef USING_cuEST

#include <algorithm>
#include <string>

#include <cuda_runtime.h>

#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libfock/cuESTMemory.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/molecule.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/psi4-dec.h"

namespace psi {

cuESTMOInts::cuESTMOInts(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options,
                         bool integral_direct)
    : primary_(primary), 
      auxiliary_(auxiliary), 
      pq_threshold_(1.0E-14), 
      fitting_condition_(1.0E-12),
      integral_direct_(integral_direct)
{
    if (!primary_ || !auxiliary_) {
        throw PSIEXCEPTION("cuESTMOInts: primary and auxiliary basis sets must be non-null.");
    }
    if (!auxiliary_->has_puream()) {
        throw PSIEXCEPTION("cuESTMOInts requires a spherical-harmonic auxiliary basis set; '" + auxiliary_->name() + "' is Cartesian.");
    }
    
    pq_threshold_ = options.get_double("INTS_TOLERANCE");
    fitting_condition_ = options.get_double("DF_FITTING_CONDITION");
    common_init();
}

cuESTMOInts::cuESTMOInts(std::shared_ptr<BasisSet> primary, Options& options)
    : primary_(primary),
      pq_threshold_(1.0E-14),
      fitting_condition_(1.0E-12),
      integral_direct_(0),
      exact_jk_(true)
{
    if (!primary_) {
        throw PSIEXCEPTION("cuESTMOInts: the primary basis set must be non-null.");
    }

    pq_threshold_ = options.get_double("INTS_TOLERANCE");
    cuest_primary_basis_ = primary_->cuest_basis();
    build_pair_list();
    build_direct_plan();
}

cuESTMOInts::~cuESTMOInts() {
    if (cuest_oe_plan_) {
        CHECK_CUEST(cuestOEIntPlanDestroy(cuest_oe_plan_));
        cuest_oe_plan_ = nullptr;
    }
    if (cuest_oeint_plan_ws_ptr_) {
        cuest_common::freeWorkspace(cuest_oeint_plan_ws_ptr_);
        cuest_oeint_plan_ws_ptr_ = nullptr;
    }
    if (cuest_df_plan_) {
        CHECK_CUEST(cuestDFIntPlanDestroy(cuest_df_plan_));
        cuest_df_plan_ = nullptr;
    }
    // the direct plan is invalid once the pair list is destroyed, so it goes first
    if (cuest_direct_plan_) {
        CHECK_CUEST(cuestDirectIntPlanDestroy(cuest_direct_plan_));
        cuest_direct_plan_ = nullptr;
    }
    if (cuest_directint_plan_ws_ptr_) {
        cuest_common::freeWorkspace(cuest_directint_plan_ws_ptr_);
        cuest_directint_plan_ws_ptr_ = nullptr;
    }
    if (cuest_pair_list_) {
        CHECK_CUEST(cuestAOPairListDestroy(cuest_pair_list_));
        cuest_pair_list_ = nullptr;
    }
    if (cuest_pair_list_ws_ptr_) {
        cuest_common::freeWorkspace(cuest_pair_list_ws_ptr_);
        cuest_pair_list_ws_ptr_ = nullptr;
    }
    if (cuest_dfint_plan_ws_ptr_) {
        cuest_common::freeWorkspace(cuest_dfint_plan_ws_ptr_);
        cuest_dfint_plan_ws_ptr_ = nullptr;
    }
}

void cuESTMOInts::build_pair_list() {
    cuestWorkspaceDescriptor_t persistentWorkspaceDescriptor;
    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;

    // AO Pair List
    auto mol = primary_->molecule();
    size_t natom = mol->natom();

    cuestAOPairListParameters_t pair_params;
    CHECK_CUEST(cuestParametersCreate(
        CUEST_AOPAIRLIST_PARAMETERS,
        reinterpret_cast<void**>(&pair_params)));

    CHECK_CUEST(cuestAOPairListCreateWorkspaceQuery(
        cuest_handle,
        cuest_primary_basis_,
        static_cast<uint64_t>(natom),
        mol->geometry().pointer()[0],
        pq_threshold_,
        pair_params,
        &persistentWorkspaceDescriptor,
        &temporaryWorkspaceDescriptor,
        nullptr));

    cuest_pair_list_ws_ptr_ = cuest_common::allocateWorkspace(&persistentWorkspaceDescriptor);
    cuestWorkspace_t* temporaryPairListWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);

    CHECK_CUEST(cuestAOPairListCreate(
        cuest_handle,
        cuest_primary_basis_,
        static_cast<uint64_t>(natom),
        mol->geometry().pointer()[0],
        pq_threshold_,
        pair_params,
        cuest_pair_list_ws_ptr_,
        temporaryPairListWorkspace,
        &cuest_pair_list_));

    cuest_common::freeWorkspace(temporaryPairListWorkspace);
    CHECK_CUEST(cuestParametersDestroy(
        CUEST_AOPAIRLIST_PARAMETERS,
        pair_params));
}

void cuESTMOInts::build_direct_plan() {
    // Default parameters: exchange fraction 1, no long-range exchange, i.e. Hartree-Fock exchange
    cuestDirectIntPlanParameters_t direct_params;
    CHECK_CUEST(cuestParametersCreate(
        CUEST_DIRECTINTPLAN_PARAMETERS,
        reinterpret_cast<void**>(&direct_params)));

    cuestWorkspaceDescriptor_t persistentWorkspaceDescriptor;
    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;

    CHECK_CUEST(cuestDirectIntPlanCreateWorkspaceQuery(
        cuest_handle,
        cuest_primary_basis_,
        cuest_pair_list_,
        direct_params,
        &persistentWorkspaceDescriptor,
        &temporaryWorkspaceDescriptor,
        nullptr));

    cuest_directint_plan_ws_ptr_ = cuest_common::allocateWorkspace(&persistentWorkspaceDescriptor);
    cuestWorkspace_t* temporaryDirectIntPlanWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);

    CHECK_CUEST(cuestDirectIntPlanCreate(
        cuest_handle,
        cuest_primary_basis_,
        cuest_pair_list_,
        direct_params,
        cuest_directint_plan_ws_ptr_,
        temporaryDirectIntPlanWorkspace,
        &cuest_direct_plan_));

    cuest_common::freeWorkspace(temporaryDirectIntPlanWorkspace);
    CHECK_CUEST(cuestParametersDestroy(
        CUEST_DIRECTINTPLAN_PARAMETERS,
        direct_params));
}

void cuESTMOInts::require_df(const char* caller) const {
    if (exact_jk_) {
        throw PSIEXCEPTION(std::string("cuESTMOInts::") + caller + ": needs a DF plan; this object is exact-JK.");
    }
}

void cuESTMOInts::require_exact_jk(const char* caller) const {
    if (!exact_jk_) {
        throw PSIEXCEPTION(std::string("cuESTMOInts::") + caller + ": needs an exact-JK plan; this object is DF.");
    }
}

void cuESTMOInts::common_init() {
    // basis handles
    cuest_primary_basis_ = primary_->cuest_basis();
    cuest_auxiliary_basis_ = auxiliary_->cuest_basis();

    build_pair_list();

    cuestWorkspaceDescriptor_t persistentWorkspaceDescriptor;
    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;

    cuestDFIntPlanParameters_t dfint_params;
    CHECK_CUEST(cuestParametersCreate(
        CUEST_DFINTPLAN_PARAMETERS,
        reinterpret_cast<void**>(&dfint_params)));

    // psi4 fits with J^{-1/2} from Matrix::power, dropping metric eigenvalues below DF_FITTING_CONDITION times the
    // largest one. MATRIXPOWER with a relative cutoff (FITTING_RELATIVE_CONDITIONING, default 1) is the cuEST
    // counterpart; the cuEST default is QR with a 1e-12 cutoff.
    auto fitting_algorithm = CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM_MATRIXPOWER;
    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFINTPLAN_PARAMETERS,
        dfint_params,
        CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM,
        &fitting_algorithm,
        sizeof(fitting_algorithm)));
    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFINTPLAN_PARAMETERS,
        dfint_params,
        CUEST_DFINTPLAN_PARAMETERS_FITTING_CUTOFF,
        &fitting_condition_,
        sizeof(double)));

    int32_t integral_direct = integral_direct_;
    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFINTPLAN_PARAMETERS,
        dfint_params,
        CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT,
        &integral_direct,
        sizeof(int32_t)));

    CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(
        cuest_handle,
        cuest_primary_basis_,
        cuest_auxiliary_basis_,
        cuest_pair_list_,
        dfint_params,
        &persistentWorkspaceDescriptor,
        &temporaryWorkspaceDescriptor,
        nullptr));

    // peak memory usage is bound by the allocation of these two workspaces if NOT using integral direct
    cuest_dfint_plan_ws_ptr_ = cuest_common::allocateWorkspace(&persistentWorkspaceDescriptor);
    cuestWorkspace_t* temporaryDFIntPlanWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);
    
    CHECK_CUEST(cuestDFIntPlanCreate(
        cuest_handle,
        cuest_primary_basis_,
        cuest_auxiliary_basis_,
        cuest_pair_list_,
        dfint_params,
        cuest_dfint_plan_ws_ptr_,
        temporaryDFIntPlanWorkspace,
        &cuest_df_plan_));

    cuest_common::freeWorkspace(temporaryDFIntPlanWorkspace);
    CHECK_CUEST(cuestParametersDestroy(
        CUEST_DFINTPLAN_PARAMETERS,
        dfint_params));
}

void cuESTMOInts::compute_3c_ints(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright,
                                  const double* d_Cleft, const double* d_Cright, double* d_out) {
    require_df("compute_3c_ints");
    if (nleft.empty() || nleft.size() != nright.size()) {
        throw PSIEXCEPTION("cuESTMOInts::compute_3c_ints: need one or more (left, right) coefficient pairs.");
    }
    for (size_t i = 0; i < nleft.size(); ++i) {
        if (nleft[i] == 0 || nright[i] == 0) {
            throw PSIEXCEPTION("cuESTMOInts::compute_3c_ints: cuEST requires at least one left and one right orbital.");
        }
    }

    // each (left, right) pair -> a [naux, nleft, nright] tensor, concatenated in d_out
    const uint64_t num_matrices = nleft.size();

    // presently there are no configurable parameters for MO ints
    cuestDFMOIntegralsComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));

    // internal scratch for the transform, 2 GB is a reasonable default.
    // this does not limit total (on device) memory usage
    cuestWorkspaceDescriptor_t variableBufferSize;
    variableBufferSize.hostBufferSizeInBytes = 0;
    variableBufferSize.deviceBufferSizeInBytes = 2000000000;

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;

    CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(
        cuest_handle,
        cuest_df_plan_,
        params,
        &variableBufferSize,
        &temporaryWorkspaceDescriptor,
        num_matrices,
        nleft.data(),
        nright.data(),
        d_Cleft,
        d_Cright,
        d_out));

    // peak memory usage is bound by the allocation of this workspace + the size of the Bia & MO coefficient buffers if using integral direct
    cuestWorkspace_t* temporaryDFMOWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);

    CHECK_CUEST(cuestDFMOIntegralsCompute(
        cuest_handle,
        cuest_df_plan_,
        params,
        &variableBufferSize,
        temporaryDFMOWorkspace,
        num_matrices,
        nleft.data(),
        nright.data(),
        d_Cleft,
        d_Cright,
        d_out));

    cuest_common::freeWorkspace(temporaryDFMOWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, params));
}

void cuESTMOInts::compute_3c_derivative(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright,
                                        const double* d_Cleft, const double* d_Cright, const double* d_tpdm,
                                        double* d_grad) {
    require_df("compute_3c_derivative");
    if (nleft.empty() || nleft.size() != nright.size()) {
        throw PSIEXCEPTION("cuESTMOInts::compute_3c_derivative: need one or more (left, right) coefficient pairs.");
    }
    for (size_t i = 0; i < nleft.size(); ++i) {
        if (nleft[i] == 0 || nright[i] == 0) {
            throw PSIEXCEPTION("cuESTMOInts::compute_3c_derivative: cuEST requires at least one left and one right orbital.");
        }
    }

    const uint64_t num_matrices = nleft.size();

    cuestDFMOIntegralsDerivativeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DFMOINTEGRALSDERIVATIVECOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));

    // internal scratch for the transform, same default as compute_3c_ints
    cuestWorkspaceDescriptor_t variableBufferSize;
    variableBufferSize.hostBufferSizeInBytes = 0;
    variableBufferSize.deviceBufferSizeInBytes = 2000000000;

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;

    CHECK_CUEST(cuestDFMOIntegralsDerivativeComputeWorkspaceQuery(
        cuest_handle,
        cuest_df_plan_,
        params,
        &variableBufferSize,
        &temporaryWorkspaceDescriptor,
        num_matrices,
        nleft.data(),
        nright.data(),
        d_Cleft,
        d_Cright,
        d_tpdm,
        d_grad));

    cuestWorkspace_t* temporaryWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);

    CHECK_CUEST(cuestDFMOIntegralsDerivativeCompute(
        cuest_handle,
        cuest_df_plan_,
        params,
        &variableBufferSize,
        temporaryWorkspace,
        num_matrices,
        nleft.data(),
        nright.data(),
        d_Cleft,
        d_Cright,
        d_tpdm,
        d_grad));

    cuest_common::freeWorkspace(temporaryWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_DFMOINTEGRALSDERIVATIVECOMPUTE_PARAMETERS, params));
}

namespace {
// Sized as in scfgrad/jk_grad.cc (query_df_derivative_workspace): the combined query has been short of what Compute
// needs, so take the larger of it and the separate Coulomb + exchange queries. The buffer pointers may be null when
// only the size is wanted.
cuestWorkspaceDescriptor_t jk_derivative_workspace(cuestDFIntPlan_t plan,
                                                   cuestDFSymmetricDerivativeComputeParameters_t params,
                                                   const cuestWorkspaceDescriptor_t* variableBufferSize,
                                                   double density_scale, const double* d_D, double coefficient_scale,
                                                   const std::vector<uint64_t>& nvec, const double* d_L,
                                                   double* d_grad) {
    const uint64_t num_matrices = nvec.size();
    cuestWorkspaceDescriptor_t combined{}, coulomb{}, exchange{};
    CHECK_CUEST(cuestDFSymmetricDerivativeComputeWorkspaceQuery(
        cuest_handle, plan, params, variableBufferSize, &combined,
        density_scale, d_D, coefficient_scale, num_matrices, nvec.data(), d_L, d_grad));
    CHECK_CUEST(cuestDFSymmetricDerivativeComputeWorkspaceQuery(
        cuest_handle, plan, params, variableBufferSize, &coulomb,
        density_scale, d_D, 0.0, num_matrices, nvec.data(), d_L, d_grad));
    CHECK_CUEST(cuestDFSymmetricDerivativeComputeWorkspaceQuery(
        cuest_handle, plan, params, variableBufferSize, &exchange,
        0.0, d_D, coefficient_scale, num_matrices, nvec.data(), d_L, d_grad));
    cuestWorkspaceDescriptor_t workspace = combined;
    workspace.hostBufferSizeInBytes =
        std::max(combined.hostBufferSizeInBytes, coulomb.hostBufferSizeInBytes + exchange.hostBufferSizeInBytes);
    workspace.deviceBufferSizeInBytes =
        std::max(combined.deviceBufferSizeInBytes, coulomb.deviceBufferSizeInBytes + exchange.deviceBufferSizeInBytes);
    return workspace;
}

cuestDFSymmetricDerivativeComputeParameters_t jk_derivative_parameters(
    cuestDFSymmetricDerivativeComputeMemoryPolicy_t policy) {
    cuestDFSymmetricDerivativeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));
    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS,
        params,
        CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_MEMORY_POLICY,
        &policy,
        sizeof(policy)));
    return params;
}
}  // namespace

size_t cuESTMOInts::query_jk_derivative(double density_scale, double coefficient_scale,
                                        const std::vector<uint64_t>& nvec,
                                        cuestDFSymmetricDerivativeComputeMemoryPolicy_t policy) const {
    require_df("query_jk_derivative");
    cuestDFSymmetricDerivativeComputeParameters_t params = jk_derivative_parameters(policy);

    // same variable buffer as compute_jk_derivative
    cuestWorkspaceDescriptor_t variableBufferSize;
    variableBufferSize.hostBufferSizeInBytes = 0;
    variableBufferSize.deviceBufferSizeInBytes = 2000000000;

    cuestWorkspaceDescriptor_t workspace = jk_derivative_workspace(
        cuest_df_plan_, params, &variableBufferSize, density_scale, nullptr, coefficient_scale, nvec, nullptr, nullptr);

    CHECK_CUEST(cuestParametersDestroy(CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS, params));
    return workspace.deviceBufferSizeInBytes;
}

void cuESTMOInts::compute_jk_derivative(double density_scale, const double* d_D, double coefficient_scale,
                                        const std::vector<uint64_t>& nvec, const double* d_L,
                                        cuestDFSymmetricDerivativeComputeMemoryPolicy_t policy, double* d_grad) {
    require_df("compute_jk_derivative");
    if (integral_direct() && coefficient_scale != 0.0) {
        throw PSIEXCEPTION("cuESTMOInts::compute_jk_derivative: the exchange gradient needs cached 3-index integrals; "
                           "it is not available on an integral-direct plan.");
    }
    for (uint64_t n : nvec) {
        if (n == 0) throw PSIEXCEPTION("cuESTMOInts::compute_jk_derivative: empty coefficient block.");
    }

    cuestDFSymmetricDerivativeComputeParameters_t params = jk_derivative_parameters(policy);

    // internal scratch for certain intermediates, 2 GB is the documented default.
    // this does not limit total (on device) memory usage
    cuestWorkspaceDescriptor_t variableBufferSize;
    variableBufferSize.hostBufferSizeInBytes = 0;
    variableBufferSize.deviceBufferSizeInBytes = 2000000000;

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor = jk_derivative_workspace(
        cuest_df_plan_, params, &variableBufferSize, density_scale, d_D, coefficient_scale, nvec, d_L, d_grad);

    cuestWorkspace_t* temporaryWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);

    CHECK_CUEST(cuestDFSymmetricDerivativeCompute(
        cuest_handle,
        cuest_df_plan_,
        params,
        &variableBufferSize,
        temporaryWorkspace,
        density_scale,
        d_D,
        coefficient_scale,
        nvec.size(),
        nvec.data(),
        d_L,
        d_grad));

    cuest_common::freeWorkspace(temporaryWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS, params));
}

void cuESTMOInts::compute_J(const double* d_D, double* d_J) {
    if (exact_jk_) {
        cuestDirectCoulombComputeParameters_t params;
        CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));

        cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;
        CHECK_CUEST(cuestDirectCoulombComputeWorkspaceQuery(
            cuest_handle, cuest_direct_plan_, params, &temporaryWorkspaceDescriptor, 1, d_D, d_J));

        cuestWorkspace_t* temporaryWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);
        CHECK_CUEST(cuestDirectCoulombCompute(
            cuest_handle, cuest_direct_plan_, params, temporaryWorkspace, 1, d_D, d_J));

        cuest_common::freeWorkspace(temporaryWorkspace);
        CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS, params));
        return;
    }

    cuestDFCoulombComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DFCOULOMBCOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;

    CHECK_CUEST(cuestDFCoulombComputeWorkspaceQuery(
        cuest_handle,
        cuest_df_plan_,
        params,
        &temporaryWorkspaceDescriptor,
        d_D,
        d_J));

    cuestWorkspace_t* temporaryWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);

    CHECK_CUEST(cuestDFCoulombCompute(
        cuest_handle,
        cuest_df_plan_,
        params,
        temporaryWorkspace,
        d_D,
        d_J));

    cuest_common::freeWorkspace(temporaryWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_DFCOULOMBCOMPUTE_PARAMETERS, params));
}

void cuESTMOInts::compute_K_nonsymmetric(uint64_t nvec, const double* d_Cleft, const double* d_Cright, double* d_K) {
    require_df("compute_K_nonsymmetric");
    cuestDFNonsymmetricExchangeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));

    // internal scratch for the exchange build, same default as compute_3c_ints
    cuestWorkspaceDescriptor_t variableBufferSize;
    variableBufferSize.hostBufferSizeInBytes = 0;
    variableBufferSize.deviceBufferSizeInBytes = 2000000000;

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;

    // a single right coefficient matrix -> a single K
    CHECK_CUEST(cuestDFNonsymmetricExchangeComputeWorkspaceQuery(
        cuest_handle,
        cuest_df_plan_,
        params,
        &variableBufferSize,
        &temporaryWorkspaceDescriptor,
        1,
        nvec,
        d_Cleft,
        d_Cright,
        d_K));

    cuestWorkspace_t* temporaryWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);

    CHECK_CUEST(cuestDFNonsymmetricExchangeCompute(
        cuest_handle,
        cuest_df_plan_,
        params,
        &variableBufferSize,
        temporaryWorkspace,
        1,
        nvec,
        d_Cleft,
        d_Cright,
        d_K));

    cuest_common::freeWorkspace(temporaryWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS, params));
}

size_t cuESTMOInts::query_3c_ints(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright) const {
    require_df("query_3c_ints");
    cuestDFMOIntegralsComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));

    // same variable buffer as compute_3c_ints
    cuestWorkspaceDescriptor_t variableBufferSize;
    variableBufferSize.hostBufferSizeInBytes = 0;
    variableBufferSize.deviceBufferSizeInBytes = 2000000000;

    // the coefficient and output buffers are optional in the query
    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;
    CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(
        cuest_handle, cuest_df_plan_, params, &variableBufferSize, &temporaryWorkspaceDescriptor,
        (uint64_t)nleft.size(), nleft.data(), nright.data(), nullptr, nullptr, nullptr));

    CHECK_CUEST(cuestParametersDestroy(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, params));
    return temporaryWorkspaceDescriptor.deviceBufferSizeInBytes;
}

size_t cuESTMOInts::query_3c_derivative(const std::vector<uint64_t>& nleft,
                                        const std::vector<uint64_t>& nright) const {
    require_df("query_3c_derivative");
    cuestDFMOIntegralsDerivativeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DFMOINTEGRALSDERIVATIVECOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));

    // same variable buffer as compute_3c_derivative
    cuestWorkspaceDescriptor_t variableBufferSize;
    variableBufferSize.hostBufferSizeInBytes = 0;
    variableBufferSize.deviceBufferSizeInBytes = 2000000000;

    // the coefficient, TPDM and gradient buffers are optional in the query
    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;
    CHECK_CUEST(cuestDFMOIntegralsDerivativeComputeWorkspaceQuery(
        cuest_handle, cuest_df_plan_, params, &variableBufferSize, &temporaryWorkspaceDescriptor,
        (uint64_t)nleft.size(), nleft.data(), nright.data(), nullptr, nullptr, nullptr, nullptr));

    CHECK_CUEST(cuestParametersDestroy(CUEST_DFMOINTEGRALSDERIVATIVECOMPUTE_PARAMETERS, params));
    return temporaryWorkspaceDescriptor.deviceBufferSizeInBytes;
}

size_t cuESTMOInts::query_J() const {
    if (exact_jk_) {
        cuestDirectCoulombComputeParameters_t params;
        CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));
        // the density and output buffers are optional in the query
        cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;
        CHECK_CUEST(cuestDirectCoulombComputeWorkspaceQuery(
            cuest_handle, cuest_direct_plan_, params, &temporaryWorkspaceDescriptor, 1, nullptr, nullptr));
        CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS, params));
        return temporaryWorkspaceDescriptor.deviceBufferSizeInBytes;
    }

    cuestDFCoulombComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DFCOULOMBCOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));

    // the density and output buffers are optional in the query
    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;
    CHECK_CUEST(cuestDFCoulombComputeWorkspaceQuery(cuest_handle, cuest_df_plan_, params,
                                                    &temporaryWorkspaceDescriptor, nullptr, nullptr));

    CHECK_CUEST(cuestParametersDestroy(CUEST_DFCOULOMBCOMPUTE_PARAMETERS, params));
    return temporaryWorkspaceDescriptor.deviceBufferSizeInBytes;
}

size_t cuESTMOInts::query_K_nonsymmetric(uint64_t nvec) const {
    require_df("query_K_nonsymmetric");
    cuestDFNonsymmetricExchangeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));

    // same variable buffer as compute_K_nonsymmetric
    cuestWorkspaceDescriptor_t variableBufferSize;
    variableBufferSize.hostBufferSizeInBytes = 0;
    variableBufferSize.deviceBufferSizeInBytes = 2000000000;

    // the coefficient and output buffers are optional in the query
    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;
    CHECK_CUEST(cuestDFNonsymmetricExchangeComputeWorkspaceQuery(cuest_handle, cuest_df_plan_, params,
                                                                 &variableBufferSize, &temporaryWorkspaceDescriptor,
                                                                 1, nvec, nullptr, nullptr, nullptr));

    CHECK_CUEST(cuestParametersDestroy(CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS, params));
    return temporaryWorkspaceDescriptor.deviceBufferSizeInBytes;
}

void cuESTMOInts::compute_K_symmetric(const double* d_D, double* d_K) {
    require_exact_jk("compute_K_symmetric");

    cuestDirectSymmetricExchangeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                      reinterpret_cast<void**>(&params)));

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;
    CHECK_CUEST(cuestDirectSymmetricExchangeComputeWorkspaceQuery(
        cuest_handle, cuest_direct_plan_, params, &temporaryWorkspaceDescriptor, 1, d_D, d_K));

    cuestWorkspace_t* temporaryWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);
    CHECK_CUEST(cuestDirectSymmetricExchangeCompute(
        cuest_handle, cuest_direct_plan_, params, temporaryWorkspace, 1, d_D, d_K));

    cuest_common::freeWorkspace(temporaryWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTSYMMETRICEXCHANGECOMPUTE_PARAMETERS, params));
}

size_t cuESTMOInts::query_K_symmetric() const {
    require_exact_jk("query_K_symmetric");

    cuestDirectSymmetricExchangeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                      reinterpret_cast<void**>(&params)));
    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;
    CHECK_CUEST(cuestDirectSymmetricExchangeComputeWorkspaceQuery(
        cuest_handle, cuest_direct_plan_, params, &temporaryWorkspaceDescriptor, 1, nullptr, nullptr));
    CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTSYMMETRICEXCHANGECOMPUTE_PARAMETERS, params));
    return temporaryWorkspaceDescriptor.deviceBufferSizeInBytes;
}

void cuESTMOInts::compute_J_bilinear_derivative(const double* d_D1, const double* d_D2, double* d_grad) {
    require_exact_jk("compute_J_bilinear_derivative");

    cuestDirectCoulombDerivativeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTCOULOMBDERIVATIVECOMPUTE_PARAMETERS,
                                      reinterpret_cast<void**>(&params)));

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;
    CHECK_CUEST(cuestDirectCoulombBilinearDerivativeComputeWorkspaceQuery(
        cuest_handle, cuest_direct_plan_, params, &temporaryWorkspaceDescriptor, 1, d_D1, d_D2, d_grad));

    cuestWorkspace_t* temporaryWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);
    CHECK_CUEST(cuestDirectCoulombBilinearDerivativeCompute(
        cuest_handle, cuest_direct_plan_, params, temporaryWorkspace, 1, d_D1, d_D2, d_grad));

    cuest_common::freeWorkspace(temporaryWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTCOULOMBDERIVATIVECOMPUTE_PARAMETERS, params));
}

size_t cuESTMOInts::query_J_bilinear_derivative() const {
    require_exact_jk("query_J_bilinear_derivative");

    cuestDirectCoulombDerivativeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTCOULOMBDERIVATIVECOMPUTE_PARAMETERS,
                                      reinterpret_cast<void**>(&params)));
    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;
    CHECK_CUEST(cuestDirectCoulombBilinearDerivativeComputeWorkspaceQuery(
        cuest_handle, cuest_direct_plan_, params, &temporaryWorkspaceDescriptor, 1, nullptr, nullptr, nullptr));
    CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTCOULOMBDERIVATIVECOMPUTE_PARAMETERS, params));
    return temporaryWorkspaceDescriptor.deviceBufferSizeInBytes;
}

void cuESTMOInts::compute_K_bilinear_derivative(const double* d_D1, const double* d_D2, double* d_grad) {
    require_exact_jk("compute_K_bilinear_derivative");

    cuestDirectSymmetricExchangeDerivativeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTSYMMETRICEXCHANGEDERIVATIVECOMPUTE_PARAMETERS,
                                      reinterpret_cast<void**>(&params)));

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;
    CHECK_CUEST(cuestDirectSymmetricExchangeBilinearDerivativeComputeWorkspaceQuery(
        cuest_handle, cuest_direct_plan_, params, &temporaryWorkspaceDescriptor, 1, d_D1, d_D2, d_grad));

    cuestWorkspace_t* temporaryWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);
    CHECK_CUEST(cuestDirectSymmetricExchangeBilinearDerivativeCompute(
        cuest_handle, cuest_direct_plan_, params, temporaryWorkspace, 1, d_D1, d_D2, d_grad));

    cuest_common::freeWorkspace(temporaryWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTSYMMETRICEXCHANGEDERIVATIVECOMPUTE_PARAMETERS, params));
}

size_t cuESTMOInts::query_K_bilinear_derivative() const {
    require_exact_jk("query_K_bilinear_derivative");

    cuestDirectSymmetricExchangeDerivativeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTSYMMETRICEXCHANGEDERIVATIVECOMPUTE_PARAMETERS,
                                      reinterpret_cast<void**>(&params)));
    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;
    CHECK_CUEST(cuestDirectSymmetricExchangeBilinearDerivativeComputeWorkspaceQuery(
        cuest_handle, cuest_direct_plan_, params, &temporaryWorkspaceDescriptor, 1, nullptr, nullptr, nullptr));
    CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTSYMMETRICEXCHANGEDERIVATIVECOMPUTE_PARAMETERS, params));
    return temporaryWorkspaceDescriptor.deviceBufferSizeInBytes;
}

void cuESTMOInts::build_oe_plan() {
    if (cuest_oe_plan_) return;

    cuestOEIntPlanParameters_t oeint_params;
    CHECK_CUEST(cuestParametersCreate(CUEST_OEINTPLAN_PARAMETERS, reinterpret_cast<void**>(&oeint_params)));

    cuestWorkspaceDescriptor_t persistentWorkspaceDescriptor;
    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;

    CHECK_CUEST(cuestOEIntPlanCreateWorkspaceQuery(
        cuest_handle,
        cuest_primary_basis_,
        cuest_pair_list_,
        oeint_params,
        &persistentWorkspaceDescriptor,
        &temporaryWorkspaceDescriptor,
        &cuest_oe_plan_));

    cuest_oeint_plan_ws_ptr_ = cuest_common::allocateWorkspace(&persistentWorkspaceDescriptor);
    cuestWorkspace_t* temporaryOEIntPlanWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);

    CHECK_CUEST(cuestOEIntPlanCreate(
        cuest_handle,
        cuest_primary_basis_,
        cuest_pair_list_,
        oeint_params,
        cuest_oeint_plan_ws_ptr_,
        temporaryOEIntPlanWorkspace,
        &cuest_oe_plan_));

    cuest_common::freeWorkspace(temporaryOEIntPlanWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_OEINTPLAN_PARAMETERS, oeint_params));
}

void cuESTMOInts::compute_overlap_derivative(const double* d_W, double* d_grad) {
    build_oe_plan();

    cuestOverlapDerivativeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_OVERLAPDERIVATIVECOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;

    CHECK_CUEST(cuestOverlapDerivativeComputeWorkspaceQuery(
        cuest_handle,
        cuest_oe_plan_,
        params,
        &temporaryWorkspaceDescriptor,
        d_W,
        d_grad));

    cuestWorkspace_t* temporaryWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);

    CHECK_CUEST(cuestOverlapDerivativeCompute(
        cuest_handle,
        cuest_oe_plan_,
        params,
        temporaryWorkspace,
        d_W,
        d_grad));

    cuest_common::freeWorkspace(temporaryWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_OVERLAPDERIVATIVECOMPUTE_PARAMETERS, params));
}

void cuESTMOInts::compute_kinetic_derivative(const double* d_D, double* d_grad) {
    build_oe_plan();

    cuestKineticDerivativeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_KINETICDERIVATIVECOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;

    CHECK_CUEST(cuestKineticDerivativeComputeWorkspaceQuery(
        cuest_handle,
        cuest_oe_plan_,
        params,
        &temporaryWorkspaceDescriptor,
        d_D,
        d_grad));

    cuestWorkspace_t* temporaryWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);

    CHECK_CUEST(cuestKineticDerivativeCompute(
        cuest_handle,
        cuest_oe_plan_,
        params,
        temporaryWorkspace,
        d_D,
        d_grad));

    cuest_common::freeWorkspace(temporaryWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_KINETICDERIVATIVECOMPUTE_PARAMETERS, params));
}

void cuESTMOInts::compute_potential_derivative(uint64_t ncharge, const double* d_xyz, const double* d_q,
                                               const double* d_D, double* d_grad_basis, double* d_grad_charge) {
    build_oe_plan();

    cuestPotentialDerivativeComputeParameters_t params;
    CHECK_CUEST(cuestParametersCreate(CUEST_POTENTIALDERIVATIVECOMPUTE_PARAMETERS, reinterpret_cast<void**>(&params)));

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor;

    CHECK_CUEST(cuestPotentialDerivativeComputeWorkspaceQuery(
        cuest_handle,
        cuest_oe_plan_,
        params,
        &temporaryWorkspaceDescriptor,
        ncharge,
        d_xyz,
        d_q,
        d_D,
        d_grad_basis,
        d_grad_charge));

    cuestWorkspace_t* temporaryWorkspace = cuest_common::allocateWorkspace(&temporaryWorkspaceDescriptor);

    CHECK_CUEST(cuestPotentialDerivativeCompute(
        cuest_handle,
        cuest_oe_plan_,
        params,
        temporaryWorkspace,
        ncharge,
        d_xyz,
        d_q,
        d_D,
        d_grad_basis,
        d_grad_charge));

    cuest_common::freeWorkspace(temporaryWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_POTENTIALDERIVATIVECOMPUTE_PARAMETERS, params));
}

}  // namespace psi

#endif  // USING_cuEST
