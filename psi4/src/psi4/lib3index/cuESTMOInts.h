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

#ifndef THREE_INDEX_CUESTMOINTS_H
#define THREE_INDEX_CUESTMOINTS_H

#ifdef USING_cuEST

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuest.h>

#include "psi4/libmints/typedefs.h"

namespace psi {

class BasisSet;
class Options;

/**
 * GPU density-fitted MO integrals via cuEST.
 *
 * Owns the cuEST AO pair list and DF integral plan built from the given
 * (primary, auxiliary) pair. The auxiliary basis decides what the integrals
 * are, so pass the basis for the method (e.g. DF_BASIS_MP2), not the SCF's.
 *
 * The cuestAOBasis_t handles themselves are owned by the BasisSet objects,
 * which this class keeps alive.
 */
class cuESTMOInts {
   protected:
    std::shared_ptr<BasisSet> primary_;
    std::shared_ptr<BasisSet> auxiliary_;

    double pq_threshold_;
    double fitting_condition_;
    int32_t integral_direct_;

    cuestAOBasis_t cuest_primary_basis_ = nullptr;
    cuestAOBasis_t cuest_auxiliary_basis_ = nullptr;
    cuestAOPairList_t cuest_pair_list_ = nullptr;
    cuestDFIntPlan_t cuest_df_plan_ = nullptr;

    cuestWorkspace_t* cuest_pair_list_ws_ptr_ = nullptr;
    cuestWorkspace_t* cuest_dfint_plan_ws_ptr_ = nullptr;

    // Exact (four-center, integral-direct) J/K plan, built instead of the DF plan by the exact-JK constructor
    bool exact_jk_ = false;
    cuestDirectIntPlan_t cuest_direct_plan_ = nullptr;
    cuestWorkspace_t* cuest_directint_plan_ws_ptr_ = nullptr;

    // One-electron plan on the same pair list, only built if a one-electron derivative is requested
    cuestOEIntPlan_t cuest_oe_plan_ = nullptr;
    cuestWorkspace_t* cuest_oeint_plan_ws_ptr_ = nullptr;

    void common_init();
    void build_pair_list();
    void build_direct_plan();
    void build_oe_plan();
    void require_df(const char* caller) const;
    void require_exact_jk(const char* caller) const;

   public:
    /// integral_direct: build the DF plan without cached 3-index integrals. Such a plan cannot do exchange
    /// (compute_K_nonsymmetric returns CUEST_STATUS_INVALID_PLAN), so a plan used for J/K builds must not set it.
    cuESTMOInts(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options,
                bool integral_direct);
    /// Exact J/K: the pair list and a cuestDirectIntPlan_t on the primary basis, no auxiliary basis and no DF plan.
    /// Only compute_J, compute_K_symmetric, the bilinear J/K derivatives and the one-electron derivatives are
    /// available; the DF calls throw.
    cuESTMOInts(std::shared_ptr<BasisSet> primary, Options& options);
    ~cuESTMOInts();

    /// True if built by the exact-JK constructor
    bool exact_jk() const { return exact_jk_; }

    cuESTMOInts(const cuESTMOInts&) = delete;
    cuESTMOInts& operator=(const cuESTMOInts&) = delete;

    /// Temporary device bytes the matching compute_* call would allocate, from cuEST's workspace queries (no compute)
    size_t query_3c_ints(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright) const;
    size_t query_3c_derivative(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright) const;
    size_t query_J() const;
    size_t query_K_nonsymmetric(uint64_t nvec) const;
    /// as compute_jk_derivative, with the same scales, block sizes and memory policy
    size_t query_jk_derivative(double density_scale, double coefficient_scale, const std::vector<uint64_t>& nvec,
                               cuestDFSymmetricDerivativeComputeMemoryPolicy_t policy) const;

    /**
     * Fitted 3-index MO integrals B(Q|lr) = sum_mn B(Q|mn) C_ml C_nr for each (left, right) pair.
     *
     * nleft / nright:    number of left / right orbitals of each pair.
     * d_Cleft / d_Cright: DEVICE buffers of the concatenated coefficient matrices, each [nmo, nbf].
     * d_out:             caller-owned DEVICE buffer of naux * sum_i nleft[i] * nright[i] doubles,
     *                    one row-major [Q][l][r] tensor per pair, concatenated.
     */
    void compute_3c_ints(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright, const double* d_Cleft,
                         const double* d_Cright, double* d_out);

    /**
     * Nuclear gradient of sum_A sum_lr gamma3(A|lr) B(A|lr), the counterpart of compute_3c_ints.
     *
     * nleft / nright / d_Cleft / d_Cright: as in compute_3c_ints.
     * d_tpdm:   DEVICE three-center TPDM, laid out exactly like the d_out of compute_3c_ints. It is
     *           assumed bra-ket symmetric; any pair symmetry or spin factor must already be folded in.
     * d_grad:   DEVICE buffer of natom * 3 doubles, overwritten (not accumulated).
     */
    void compute_3c_derivative(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright,
                               const double* d_Cleft, const double* d_Cright, const double* d_tpdm, double* d_grad);

    /// True if the DF plan was built integral-direct; such a plan has no exchange or exchange gradient.
    bool integral_direct() const { return integral_direct_ != 0; }

    /**
     * Nuclear gradient of the symmetric DF J/K energy (cuestDFSymmetricDerivativeCompute),
     *     E = s_D sum D_mn (mn|ls) D_ls + s_C sum_n sum (ml|ns) D(n)_mn D(n)_ls,   D(n) = L(n)^T L(n),
     * with the plan's exchange fraction (default 1) folded into the exchange term.
     *
     * d_D:       DEVICE symmetric AO density [nbf, nbf].
     * nvec:      number of rows of each coefficient block L(n).
     * d_L:       DEVICE coefficient blocks [sum_n nvec[n], nbf], concatenated.
     * policy:    cuEST memory policy. OVERWRITE leaves the DF plan unusable, so it is only for the last call.
     * d_grad:    DEVICE buffer of natom * 3 doubles, overwritten (not accumulated).
     *
     * Exchange requires a plan with cached 3-index integrals; an integral-direct plan throws here.
     */
    void compute_jk_derivative(double density_scale, const double* d_D, double coefficient_scale,
                               const std::vector<uint64_t>& nvec, const double* d_L,
                               cuestDFSymmetricDerivativeComputeMemoryPolicy_t policy, double* d_grad);

    /// J(D) for a DEVICE symmetric AO density [nbf, nbf]; d_J is overwritten. Fitted on a DF plan, exact
    /// (cuestDirectCoulombCompute) on an exact-JK one.
    void compute_J(const double* d_D, double* d_J);

    /// Exact-JK only. K_pr = sum_qs (pq|rs) D_qs (cuestDirectSymmetricExchangeCompute) for a DEVICE symmetric AO
    /// density [nbf, nbf]; a nonsymmetric one gives undefined results. d_K is overwritten.
    void compute_K_symmetric(const double* d_D, double* d_K);
    size_t query_K_symmetric() const;

    /// Exact-JK only. Nuclear gradients of the bilinear forms, at fixed densities (no response or overlap terms),
    ///     J^x[D1, D2] = sum D1_pq (pq|rs)^x D2_rs   (cuestDirectCoulombBilinearDerivativeCompute)
    ///     K^x[D1, D2] = sum D1_pq (pr|qs)^x D2_rs   (cuestDirectSymmetricExchangeBilinearDerivativeCompute)
    /// D1, D2: DEVICE AO densities [nbf, nbf], both symmetric for K^x. d_grad [natom, 3] is overwritten.
    void compute_J_bilinear_derivative(const double* d_D1, const double* d_D2, double* d_grad);
    void compute_K_bilinear_derivative(const double* d_D1, const double* d_D2, double* d_grad);
    size_t query_J_bilinear_derivative() const;
    size_t query_K_bilinear_derivative() const;

    /**
     * K_mn = sum_ls (ml|ns) sum_i L_il R_is with DEVICE coefficient buffers d_Cleft, d_Cright of
     * shape [nvec, nbf]; d_K [nbf, nbf] is overwritten.
     */
    void compute_K_nonsymmetric(uint64_t nvec, const double* d_Cleft, const double* d_Cright, double* d_K);

    /// One-electron derivative integrals contracted with a DEVICE AO matrix [nbf, nbf]; d_grad [natom, 3] is overwritten.
    void compute_overlap_derivative(const double* d_W, double* d_grad);
    void compute_kinetic_derivative(const double* d_D, double* d_grad);
    /// Point charges q at xyz (DEVICE, [ncharge] and [ncharge, 3]); basis and charge parts come back separately.
    void compute_potential_derivative(uint64_t ncharge, const double* d_xyz, const double* d_q, const double* d_D,
                                      double* d_grad_basis, double* d_grad_charge);
};

}  // namespace psi

#endif  // USING_cuEST
#endif  // THREE_INDEX_CUESTMOINTS_H
