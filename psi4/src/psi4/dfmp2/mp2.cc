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

#include "mp2.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include "psi4/psi4-dec.h"
#include "psi4/physconst.h"
#include "psi4/psifiles.h"

#include "psi4/lib3index/3index.h"
#include "psi4/libfock/apps.h"
#include "psi4/libfock/jk.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/extern.h"
#include "psi4/libmints/integral.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/mintshelper.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/oeprop.h"
#include "psi4/libmints/twobody.h"
#include "psi4/libmints/vector.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/process.h"
#include "psi4/libpsio/psio.h"
#include "psi4/libpsio/psio.hpp"
#include "psi4/libqt/qt.h"

#include "corr_grad.h"

#ifdef USING_cuEST
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <cuest.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#include "mp2_kernels.h"
#include "psi4/lib3index/cuESTMOInts.h"
#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libfock/cuESTMemory.h"

extern cudaStream_t stream_handle;
extern cuestHandle_t cuest_handle;
extern cublasHandle_t cublas_handle;
extern cusolverDnHandle_t cusolver_handle;
#endif

namespace psi {
namespace dfmp2 {

void DFMP2::compute_opdm_and_nos(const SharedMatrix Dnosym, SharedMatrix Dso, SharedMatrix Cno, SharedVector occ) {
    // The density matrix
    auto c1MO_c1NO = std::make_shared<Matrix>("NOs", nmo_, nmo_);
    auto occ_c1 = std::make_shared<Vector>("NO Occupations", nmo_);
    Dnosym->diagonalize(c1MO_c1NO, occ_c1, descending);
    // Rotate the canonical MOs to NOs
    auto AO_c1MO = reference_wavefunction_->Ca_subset("AO");
    auto AO_c1NO = AO_c1MO->clone();
    AO_c1NO->gemm(false, false, 1.0, AO_c1MO, c1MO_c1NO, 0.0);
    // Reapply the symmetry to the AO dimension
    auto AO_SO = reference_wavefunction_->aotoso();
    auto SO_c1NO = std::make_shared<Matrix>(nirrep_, (const int*)nsopi_, nmo_);
    SO_c1NO->set_name("SO to C1 NO");
    for (int h = 0; h < nirrep_; ++h) {
        int so_h = nsopi_[h];
        if (so_h) {
            double** pAOSO = AO_SO->pointer(h);
            double** pAONO = AO_c1NO->pointer(0);
            double** pSONO = SO_c1NO->pointer(h);
            C_DGEMM('T', 'N', so_h, nmo_, nso_, 1.0, pAOSO[0], so_h, pAONO[0], nmo_, 0.0, pSONO[0], nmo_);
        }
    }
    // Now, copy over the full matrix, whenever nonzero columns are
    for (int h = 0; h < nirrep_; ++h) {
        if (nsopi_[h] == 0) continue;
        std::vector<double> CStemp(nsopi_[h]);
        auto pC1 = SO_c1NO->pointer(h);
        auto Smat = S_->pointer(h);
        int symcol = 0;
        for (int col = 0; col < nmo_; ++col) {
            // Compute orthonormalized self-overlap, to see if it's nonzero.
            // If it is, grab this orbital and store it in the symmetry NO matrix.
            C_DGEMV('n', nsopi_[h], nsopi_[h], 1.0, Smat[0], nsopi_[h], &(pC1[0][col]), nmo_, 0.0, CStemp.data(), 1);
            double overlap = C_DDOT(nsopi_[h], CStemp.data(), 1, &(pC1[0][col]), nmo_);
            if (overlap > 0.8) {
                for (int row = 0; row < nsopi_[h]; ++row) {
                    Cno->set(h, row, symcol, pC1[row][col]);
                }
                occ->set(h, symcol, occ_c1->get(col));
                symcol++;
            }
        }
        if (symcol != nmopi_[h]) {
            outfile->Printf(
                "Problem determining natural orbital and density matrix symmetries.\n"
                "Future calls to oeprop using this density will not work. Try disabling symmetry.\n\n");
            occ->zero();
            Cno->zero();
            Dso->zero();
            return;
        }
    }

    // Backtransform Density matrix to the SO basis
    //
    // D(SO) = C[SO->MO(c1)] D[MO] SO->MO[C1]t
    //       = C[SO->MO(c1)] U[MO(c1)->NO(c1)] diag(NO occ) U[MO(c1)->NO(c1)]t C[SO->MO(c1)]t
    //       = C[SO->NO(c1)] diag(NO occ) C[SO->NO(c1)]t
    //
    // Now we're finished with the MO(c1)->NO(c1) matrix, use it as scratch for diag(NO occ)
    c1MO_c1NO->set_diagonal(occ_c1);
    auto temp = std::make_shared<Matrix>(nirrep_, (const int*)nsopi_, nmo_);
    for (int h = 0; h < nirrep_; ++h) {
        int so_h = nsopi_[h];
        if (so_h) {
            double** ptemp = temp->pointer(h);
            double** pDso = Dso->pointer(h);
            double** pC = SO_c1NO->pointer(h);
            double** pOcc = c1MO_c1NO->pointer(0);
            // temp = C[SO->MO(c1)] X diag(NO occ)
            C_DGEMM('N', 'N', so_h, nmo_, nmo_, 1.0, pC[0], nmo_, pOcc[0], nmo_, 0.0, ptemp[0], nmo_);
            // Da = C[SO->MO(c1)] X diag(NO occ)
            C_DGEMM('N', 'T', so_h, so_h, nmo_, 1.0, ptemp[0], nmo_, pC[0], nmo_, 0.0, pDso[0], so_h);
        }
    }
}

void DFMP2::block_status(std::vector<int> inds, const char* file, int line) {
    bool gimp = false;
    if (inds.size() > 2) {
        gimp = ((inds[inds.size() - 1] - inds[inds.size() - 2]) != (inds[1] - inds[0]));
    }
    printf("%s:%d %zu %s %d %d\n", file, line, inds.size(), (gimp ? "GIMP" : "NOT GIMP"), inds[1] - inds[0],
           inds[inds.size() - 1] - inds[inds.size() - 2]);
}
void DFMP2::block_status(std::vector<size_t> inds, const char* file, int line) {
    bool gimp = false;
    if (inds.size() > 2) {
        gimp = ((inds[inds.size() - 1] - inds[inds.size() - 2]) != (inds[1] - inds[0]));
    }
    printf("%s:%d %zu %s %zu %zu\n", file, line, inds.size(), (gimp ? "GIMP" : "NOT GIMP"), inds[1] - inds[0],
           inds[inds.size() - 1] - inds[inds.size() - 2]);
}

DFMP2::DFMP2(SharedWavefunction ref_wfn, Options& options, std::shared_ptr<PSIO> psio) : Wavefunction(options) {
    shallow_copy(ref_wfn);
    reference_wavefunction_ = ref_wfn;
    psio_ = psio;

    common_init();
}
DFMP2::~DFMP2() {}
void DFMP2::common_init() {
    print_ = options_.get_int("PRINT");
    debug_ = options_.get_int("DEBUG");

    // if (options_.get_str("REFERENCE") == "ROHF" || options_.get_str("REFERENCE") == "CUHF")
    //    throw PSIEXCEPTION("SemiCanonical transform does not work at the moment");
    // reference_wavefunction_->semicanonicalize();

    // copy(reference_wavefunction_);
    name_ = "DF-MP2";
    set_module("dfmp2");

    variables_["MP2 SINGLES ENERGY"] = 0.0;
    variables_["MP2 DOUBLES ENERGY"] = 0.0;
    variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"] = 0.0;
    variables_["MP2 SAME-SPIN CORRELATION ENERGY"] = 0.0;
    variables_["SCF TOTAL ENERGY"] = reference_wavefunction_->energy();

    sss_ = options_.get_double("MP2_SS_SCALE");
    oss_ = options_.get_double("MP2_OS_SCALE");

    ribasis_ = get_basisset("DF_BASIS_MP2");
}
double DFMP2::compute_energy() {
    print_header();
    auto num_alpha_excit = std::min(Ca_subset("AO", "ACTIVE_OCC")->colspi()[0], Ca_subset("AO", "ACTIVE_VIR")->colspi()[0]);
    auto num_beta_excit = std::min(Cb_subset("AO", "ACTIVE_OCC")->colspi()[0], Cb_subset("AO", "ACTIVE_VIR")->colspi()[0]);
    if (num_alpha_excit + num_beta_excit < 2) {
        outfile->Printf("  Warning: no MP2 calculation performed on system with alpha ACTIVE_OCC (%d), beta ACTIVE_OCC (%d), alpha ACTIVE_VIR (%d), beta ACTIVE_VIR (%d); returning 0.0 by definition.\n", Ca_subset("AO", "ACTIVE_OCC")->colspi()[0], Cb_subset("AO", "ACTIVE_OCC")->colspi()[0], Ca_subset("AO", "ACTIVE_VIR")->colspi()[0], Cb_subset("AO", "ACTIVE_VIR")->colspi()[0]);
        variables_["MP2 SINGLES ENERGY"] = 0.0;
        variables_["MP2 SAME-SPIN CORRELATION ENERGY"] = 0.0;
        variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"] = 0.0;
        variables_["MP2 CORRELATION ENERGY"] = 0.0;
        print_energies();
        energy_ = variables_["MP2 TOTAL ENERGY"];
        return variables_["MP2 TOTAL ENERGY"];
    }

    if (!use_cuest_) {
        timer_on("DFMP2 Singles");
        form_singles();
        timer_off("DFMP2 Singles");
        timer_on("DFMP2 Aia");
        form_Aia();
        timer_off("DFMP2 Aia");
    }
    timer_on("DFMP2 Bia");
    form_Bia();
    timer_off("DFMP2 Bia");
    timer_on("DFMP2 Energy");
    form_energy();
    timer_off("DFMP2 Energy");
    print_energies();
    energy_ = variables_["MP2 TOTAL ENERGY"];

    return variables_["MP2 TOTAL ENERGY"];
}
SharedMatrix DFMP2::compute_gradient() {
    print_header();

    if (Ca_subset("AO", "ACTIVE_OCC")->colspi()[0] == 0) {
        if (Cb_subset("AO", "ACTIVE_OCC")->colspi()[0] == 0) {
            throw PSIEXCEPTION("There are no occupied orbitals with alpha or beta spin.");
        }
        throw PSIEXCEPTION("There are no occupied orbitals with alpha spin.");
    }
    if (Cb_subset("AO", "ACTIVE_OCC")->colspi()[0] == 0) {
        throw PSIEXCEPTION("There are no occupied orbitals with beta spin.");
    }

    if (Ca_subset("AO", "ACTIVE_VIR")->colspi()[0] == 0) {
        if (Cb_subset("AO", "ACTIVE_VIR")->colspi()[0] == 0) {
            throw PSIEXCEPTION("There are no virtual orbitals with alpha or beta spin.");
        }
        throw PSIEXCEPTION("There are no virtual orbitals with alpha spin.");
    }
    if (Cb_subset("AO", "ACTIVE_VIR")->colspi()[0] == 0) {
        throw PSIEXCEPTION("There are no virtual orbitals with beta spin.");
    }

    timer_on("DFMP2 Singles");
    form_singles();
    timer_off("DFMP2 Singles");

    timer_on("DFMP2 Aia");
    form_Aia();
    timer_off("DFMP2 Aia");

    timer_on("DFMP2 iaB");
    form_Bia_Cia();
    timer_off("DFMP2 iaB");

    timer_on("DFMP2 aiB");
    form_Bia_transpose();
    timer_off("DFMP2 aiB");

    timer_on("DFMP2 Tij");
    form_Pab();
    timer_off("DFMP2 Tij");

    timer_on("DFMP2 Tab");
    form_Pij();
    timer_off("DFMP2 Tab");

    timer_on("DFMP2 gamma");
    form_gamma();
    timer_off("DFMP2 gamma");

    timer_on("DFMP2 Gia");
    form_G_transpose();
    timer_off("DFMP2 Gia");

    timer_on("DFMP2 AB^x");
    form_AB_x_terms();
    timer_off("DFMP2 AB^x");

    timer_on("DFMP2 Amn^x");
    form_Amn_x_terms();
    timer_off("DFMP2 Amn^x");

    timer_on("DFMP2 L");
    form_L();
    timer_off("DFMP2 L");

    timer_on("DFMP2 P");
    form_P();
    timer_off("DFMP2 P");

    timer_on("DFMP2 W");
    form_W();
    timer_off("DFMP2 W");

    timer_on("DFMP2 Z");
    form_Z();
    timer_off("DFMP2 Z");

    if (options_.get_bool("ONEPDM")) {
        print_energies();
        energy_ = variables_["MP2 TOTAL ENERGY"];
        return std::make_shared<Matrix>("nullptr", 0, 0);
    }

    timer_on("DFMP2 grad");
    form_gradient();
    timer_off("DFMP2 grad");

    print_energies();
    energy_ = variables_["MP2 TOTAL ENERGY"];

    // Symmetrize the gradient to remove noise
    gradients_["Total"]->symmetrize_gradient(molecule_);

    print_gradients();

    return gradients_["Total"];
}
void DFMP2::form_singles() {
    double E_singles_a = 0.0;
    double E_singles_b = 0.0;

    auto Caocc_a = Ca_subset("SO", "ACTIVE_OCC");
    auto Cavir_a = Ca_subset("SO", "ACTIVE_VIR");
    auto Caocc_b = Cb_subset("SO", "ACTIVE_OCC");
    auto Cavir_b = Cb_subset("SO", "ACTIVE_VIR");

    auto eps_aocc_a = epsilon_a_subset("SO", "ACTIVE_OCC");
    auto eps_avir_a = epsilon_a_subset("SO", "ACTIVE_VIR");
    auto eps_aocc_b = epsilon_b_subset("SO", "ACTIVE_OCC");
    auto eps_avir_b = epsilon_b_subset("SO", "ACTIVE_VIR");

    auto Fia_a = linalg::triplet(Caocc_a, Fa_, Cavir_a, true, false, false);
    auto Fia_b = linalg::triplet(Caocc_b, Fb_, Cavir_b, true, false, false);

    // DEFINITION: E_singles = - f^i_a f^a_i / (ea - ei)
    // Alpha spin
    for (int h = 0; h < Caocc_a->nirrep(); h++) {
        int nso = Fa_->rowspi()[h];
        int naocc = Caocc_a->colspi()[h];
        int navir = Cavir_a->colspi()[h];

        if (!nso || !naocc || !navir) continue;

        auto Fmop = Fia_a->pointer(h);

        auto eps_i = eps_aocc_a->pointer(h);
        auto eps_a = eps_avir_a->pointer(h);

        for (int i = 0; i < naocc; i++) {
            for (int a = 0; a < navir; a++) {
                E_singles_a -= Fmop[i][a] * Fmop[i][a] / (eps_a[a] - eps_i[i]);
            }
        }
    }

    // Beta spin
    for (int h = 0; h < Caocc_b->nirrep(); h++) {
        int nso = Fb_->rowspi()[h];
        int naocc = Caocc_b->colspi()[h];
        int navir = Cavir_b->colspi()[h];

        if (!nso || !naocc || !navir) continue;

        auto Fmop = Fia_b->pointer(h);

        auto eps_i = eps_aocc_b->pointer(h);
        auto eps_a = eps_avir_b->pointer(h);

        for (int i = 0; i < naocc; i++) {
            for (int a = 0; a < navir; a++) {
                E_singles_b -= Fmop[i][a] * Fmop[i][a] / (eps_a[a] - eps_i[i]);
            }
        }
    }

    variables_["MP2 SINGLES ENERGY"] = E_singles_a + E_singles_b;

    if (debug_) {
        Caocc_a->print();
        Cavir_a->print();
        eps_aocc_a->print();
        eps_avir_a->print();
        Caocc_b->print();
        Cavir_b->print();
        eps_aocc_b->print();
        eps_avir_b->print();

        Fia_a->print();
        Fia_b->print();
        outfile->Printf("  Alpha singles energy = %24.16E\n", E_singles_a);
        outfile->Printf("  Beta  singles energy = %24.16E\n\n", E_singles_b);
    }
}
SharedMatrix DFMP2::form_inverse_metric() {
    timer_on("DFMP2 Metric");

    int naux = ribasis_->nbf();

    // Load inverse metric from the SCF three-index integral file if it exists
    if (options_.get_str("DF_INTS_IO") == "LOAD") {
        auto Jm12 = std::make_shared<Matrix>("SO Basis Fitting Inverse (Eig)", naux, naux);
        outfile->Printf("\t Will attempt to load fitting metric from file %d.\n\n", PSIF_DFSCF_BJ);
        psio_->open(PSIF_DFSCF_BJ, PSIO_OPEN_OLD);
        psio_->read_entry(PSIF_DFSCF_BJ, "DFMP2 Jm12", (char*)Jm12->pointer()[0], sizeof(double) * naux * naux);
        psio_->close(PSIF_DFSCF_BJ, 1);

        timer_off("DFMP2 Metric");

        return Jm12;

    } else {
        // Form the inverse metric manually
        auto metric = std::make_shared<FittingMetric>(ribasis_, true);
        metric->form_eig_inverse(options_.get_double("DF_FITTING_CONDITION"));
        auto Jm12 = metric->get_metric();

        // Save inverse metric to the SCF three-index integral file if it exists
        if (options_.get_str("DF_INTS_IO") == "SAVE") {
            outfile->Printf("\t Will save fitting metric to file %d.\n\n", PSIF_DFSCF_BJ);
            psio_->open(PSIF_DFSCF_BJ, PSIO_OPEN_OLD);
            psio_->write_entry(PSIF_DFSCF_BJ, "DFMP2 Jm12", (char*)Jm12->pointer()[0], sizeof(double) * naux * naux);
            psio_->close(PSIF_DFSCF_BJ, 1);
        }

        timer_off("DFMP2 Metric");

        return Jm12;
    }
}
void DFMP2::apply_fitting(SharedMatrix Jm12, size_t file, size_t naux, size_t nia) {
    // Memory constraints
    size_t Jmem = naux * naux;
    size_t doubles = (size_t)(options_.get_double("DFMP2_MEM_FACTOR") * (memory_ / 8L));
    if (doubles < 2L * Jmem) {
        throw PSIEXCEPTION("DFMP2: More memory required for tractable disk transpose");
    }
    size_t rem = (doubles - Jmem) / 2L;
    size_t max_nia = (rem / naux);
    max_nia = (max_nia > nia ? nia : max_nia);
    max_nia = (max_nia < 1L ? 1L : max_nia);

    // Block sizing
    std::vector<size_t> ia_starts;
    ia_starts.push_back(0);
    for (size_t ia = 0L; ia < nia; ia += max_nia) {
        if (ia + max_nia >= nia) {
            ia_starts.push_back(nia);
        } else {
            ia_starts.push_back(ia + max_nia);
        }
    }
    // block_status(ia_starts, __FILE__,__LINE__);

    // Tensor blocks
    auto Aia = std::make_shared<Matrix>("A(Q|ia)", naux, max_nia);
    auto Bia = std::make_shared<Matrix>("B(Q|ia)", max_nia, naux);
    auto Aiap = Aia->pointer();
    auto Biap = Bia->pointer();
    auto Jp = Jm12->pointer();

    // Loop through blocks
    psio_->open(file, PSIO_OPEN_OLD);
    psio_address next_AIA = PSIO_ZERO;
    psio_address next_BIA = PSIO_ZERO;
    for (int block = 0; block < ia_starts.size() - 1; block++) {
        // Sizing
        size_t ia_start = ia_starts[block];
        size_t ia_stop = ia_starts[block + 1];
        size_t ncols = ia_stop - ia_start;

        // Read Aia
        timer_on("DFMP2 Aia Read");
        for (size_t Q = 0; Q < naux; Q++) {
            next_AIA = psio_get_address(PSIO_ZERO, sizeof(double) * (Q * nia + ia_start));
            psio_->read(file, "A(Q|ia)", (char*)Aiap[Q], sizeof(double) * ncols, next_AIA, &next_AIA);
        }
        timer_off("DFMP2 Aia Read");

        // DEFINITION: B(ia|Q) := A(ia|A)(A|Q)
        timer_on("DFMP2 (ia|A)(A|Q)");
        C_DGEMM('T', 'N', ncols, naux, naux, 1.0, Aiap[0], max_nia, Jp[0], naux, 0.0, Biap[0], naux);
        timer_off("DFMP2 (ia|A)(A|Q)");

        timer_on("DFMP2 Bia Write");
        psio_->write(file, "B(ia|Q)", (char*)Biap[0], sizeof(double) * ncols * naux, next_BIA, &next_BIA);
        timer_off("DFMP2 Bia Write");
    }
    psio_->close(file, 1);
}
void DFMP2::apply_fitting_grad(SharedMatrix Jm12, size_t file, size_t naux, size_t nia) {
    // Memory constraints
    size_t Jmem = naux * naux;
    size_t doubles = (size_t)(options_.get_double("DFMP2_MEM_FACTOR") * (memory_ / 8L));
    if (doubles < 2L * Jmem) {
        throw PSIEXCEPTION("DFMP2: More memory required for tractable disk transpose");
    }
    size_t rem = (doubles - Jmem) / 2L;
    size_t max_nia = (rem / naux);
    max_nia = (max_nia > nia ? nia : max_nia);
    max_nia = (max_nia < 1L ? 1L : max_nia);

    // Block sizing
    std::vector<size_t> ia_starts;
    ia_starts.push_back(0);
    for (size_t ia = 0L; ia < nia; ia += max_nia) {
        if (ia + max_nia >= nia) {
            ia_starts.push_back(nia);
        } else {
            ia_starts.push_back(ia + max_nia);
        }
    }
    // block_status(ia_starts, __FILE__,__LINE__);

    // Tensor blocks
    auto Bia = std::make_shared<Matrix>("B(ia|Q)", max_nia, naux);
    auto Cia = std::make_shared<Matrix>("C(ia|Q)", max_nia, naux);
    auto Biap = Bia->pointer();
    auto Ciap = Cia->pointer();
    auto Jp = Jm12->pointer();

    // Loop through blocks
    psio_->open(file, PSIO_OPEN_OLD);
    psio_address next_BIA = PSIO_ZERO;
    psio_address next_CIA = PSIO_ZERO;
    for (int block = 0; block < ia_starts.size() - 1; block++) {
        // Sizing
        size_t ia_start = ia_starts[block];
        size_t ia_stop = ia_starts[block + 1];
        size_t ncols = ia_stop - ia_start;

        timer_on("DFMP2 Bia Read");
        psio_->read(file, "B(ia|Q)", (char*)Biap[0], sizeof(double) * ncols * naux, next_BIA, &next_BIA);
        timer_off("DFMP2 Bia Read");

        // DEFINITION: C(ia|Q) := B(ia|B)(C|Q)
        timer_on("DFMP2 (ia|B)(B|Q)");
        C_DGEMM('N', 'N', ncols, naux, naux, 1.0, Biap[0], naux, Jp[0], naux, 0.0, Ciap[0], naux);
        timer_off("DFMP2 (ia|B)(B|Q)");

        timer_on("DFMP2 Cia Write");
        psio_->write(file, "C(ia|Q)", (char*)Ciap[0], sizeof(double) * ncols * naux, next_CIA, &next_CIA);
        timer_off("DFMP2 Cia Write");
    }
    psio_->close(file, 1);
}
void DFMP2::apply_gamma(size_t file, size_t naux, size_t nia) {
    size_t Jmem = naux * naux;
    size_t doubles = (size_t)(options_.get_double("DFMP2_MEM_FACTOR") * (memory_ / 8L));
    if (doubles < 1L * Jmem) {
        throw PSIEXCEPTION("DFMP2: More memory required for gamma");
    }
    size_t rem = (doubles - Jmem) / 2L;
    size_t max_nia = (rem / naux);
    max_nia = (max_nia > nia ? nia : max_nia);
    max_nia = (max_nia < 1L ? 1L : max_nia);

    // Block sizing
    std::vector<size_t> ia_starts;
    ia_starts.push_back(0);
    for (size_t ia = 0L; ia < nia; ia += max_nia) {
        if (ia + max_nia >= nia) {
            ia_starts.push_back(nia);
        } else {
            ia_starts.push_back(ia + max_nia);
        }
    }
    // block_status(ia_starts, __FILE__,__LINE__);

    // Tensor blocks
    auto Gia = std::make_shared<Matrix>("G(ia|Q)", max_nia, naux);
    auto Cia = std::make_shared<Matrix>("C(ia|Q)", max_nia, naux);
    auto G = std::make_shared<Matrix>("G_PQ", naux, naux);
    double** Giap = Gia->pointer();
    double** Ciap = Cia->pointer();
    double** Gp = G->pointer();

    // Loop through blocks
    psio_->open(file, PSIO_OPEN_OLD);
    psio_address next_GIA = PSIO_ZERO;
    psio_address next_CIA = PSIO_ZERO;
    for (int block = 0; block < ia_starts.size() - 1; block++) {
        // Sizing
        size_t ia_start = ia_starts[block];
        size_t ia_stop = ia_starts[block + 1];
        size_t ncols = ia_stop - ia_start;

        timer_on("DFMP2 Gia Read");
        psio_->read(file, "G(ia|Q)", (char*)Giap[0], sizeof(double) * ncols * naux, next_GIA, &next_GIA);
        timer_off("DFMP2 Gia Read");

        timer_on("DFMP2 Cia Read");
        psio_->read(file, "C(ia|Q)", (char*)Ciap[0], sizeof(double) * ncols * naux, next_CIA, &next_CIA);
        timer_off("DFMP2 Cia Read");

        // DEFINITION: G_PQ := G(ia|P)C(ia|Q)
        // Eq. 3, 23 of DiStasio
        // This is spin-summed becuase G(ia|P) is
        // This term is contracted against metric derivatives
        timer_on("DFMP2 g");
        C_DGEMM('T', 'N', naux, naux, ncols, 1.0, Giap[0], naux, Ciap[0], naux, 1.0, Gp[0], naux);
        timer_off("DFMP2 g");
    }

    G->save(psio_, file, Matrix::SaveType::SubBlocks);

    psio_->close(file, 1);
}
void DFMP2::apply_G_transpose(size_t file, size_t naux, size_t nia) {
    // Memory constraints
    size_t doubles = (size_t)(options_.get_double("DFMP2_MEM_FACTOR") * (memory_ / 8L));
    size_t max_nia = (doubles / naux);
    max_nia = (max_nia > nia ? nia : max_nia);
    max_nia = (max_nia < 1L ? 1L : max_nia);

    // Block sizing
    std::vector<size_t> ia_starts;
    ia_starts.push_back(0);
    for (size_t ia = 0L; ia < nia; ia += max_nia) {
        if (ia + max_nia >= nia) {
            ia_starts.push_back(nia);
        } else {
            ia_starts.push_back(ia + max_nia);
        }
    }
    // block_status(ia_starts, __FILE__,__LINE__);

    // Prestripe
    psio_->open(file, PSIO_OPEN_OLD);
    psio_address next_QIA = PSIO_ZERO;
    std::vector<double> temp(nia, 0);
    for (int Q = 0; Q < naux; Q++) {
        psio_->write(file, "G(Q|ia)", (char*)temp.data(), sizeof(double) * nia, next_QIA, &next_QIA);
    }
    std::vector<double>().swap(temp); // Dirty trick to clear temp memory immediately.
    next_QIA = PSIO_ZERO;
    psio_address next_IAQ = PSIO_ZERO;

    // Tensor blocks
    auto Qia = std::make_shared<Matrix>("G (Q|ia)", naux, max_nia);
    auto iaQ = std::make_shared<Matrix>("G (ia|Q)", max_nia, naux);
    auto Qiap = Qia->pointer();
    auto iaQp = iaQ->pointer();

    // Loop through blocks
    for (int block = 0; block < ia_starts.size() - 1; block++) {
        // Sizing
        size_t ia_start = ia_starts[block];
        size_t ia_stop = ia_starts[block + 1];
        size_t ncols = ia_stop - ia_start;

        // Read Gia
        timer_on("DFMP2 Gia Read");
        psio_->read(file, "G(ia|Q)", (char*)iaQp[0], sizeof(double) * ncols * naux, next_IAQ, &next_IAQ);
        timer_off("DFMP2 Gia Read");

        // Transpose
        for (int Q = 0; Q < naux; Q++) {
            C_DCOPY(ncols, &iaQp[0][Q], naux, Qiap[Q], 1);
        }

        // DEFINITION: G(Q|ia) := G(ia|Q)

        // Write Gia^\dagger
        timer_on("DFMP2 aiG Write");
        for (size_t Q = 0; Q < naux; Q++) {
            next_QIA = psio_get_address(PSIO_ZERO, sizeof(double) * (Q * nia + ia_start));
            psio_->write(file, "G(Q|ia)", (char*)Qiap[Q], sizeof(double) * ncols, next_QIA, &next_QIA);
        }
        timer_off("DFMP2 aiG Write");
    }
    psio_->close(file, 1);
}
void DFMP2::apply_B_transpose(size_t file, size_t naux, size_t naocc, size_t navir) {
    // Memory constraints
    size_t doubles = (size_t)(options_.get_double("DFMP2_MEM_FACTOR") * (memory_ / 8L));
    size_t rows = doubles / (1L * naocc * naux);
    int max_A = (rows <= 0L ? 1L : rows);
    max_A = (rows > navir ? navir : rows);

    // Block sizing
    std::vector<int> a_starts;
    a_starts.push_back(0);
    for (int a = 0; a < navir; a += max_A) {
        if (a + max_A >= navir) {
            a_starts.push_back(navir);
        } else {
            a_starts.push_back(a + max_A);
        }
    }
    // block_status(a_starts, __FILE__,__LINE__);

    // Buffers
    auto Bia = std::make_shared<Matrix>("B(ia|Q)", max_A * naocc, naux);
    double** Biap = Bia->pointer();

    // Loop through blocks
    psio_->open(file, PSIO_OPEN_OLD);
    psio_address next_BIA = PSIO_ZERO;
    psio_address next_BAI = PSIO_ZERO;
    for (int block = 0; block < a_starts.size() - 1; block++) {
        // Sizing
        int a_start = a_starts[block];
        int a_stop = a_starts[block + 1];
        int na = a_stop - a_start;

        for (int a = 0; a < na; a++) {
            for (int i = 0; i < naocc; i++) {
                next_BIA = psio_get_address(PSIO_ZERO, sizeof(double) * (i * navir * naux + (a + a_start) * naux));
                psio_->read(file, "B(ia|Q)", (char*)Biap[a * naocc + i], sizeof(double) * naux, next_BIA, &next_BIA);
            }
        }

        psio_->write(file, "B(ai|Q)", (char*)Biap[0], sizeof(double) * na * naocc * naux, next_BAI, &next_BAI);
    }
    psio_->close(file, 1);
}
void DFMP2::print_energies() {
    variables_["MP2 DOUBLES ENERGY"] = variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"] +
                                       variables_["MP2 SAME-SPIN CORRELATION ENERGY"];
    variables_["MP2 CORRELATION ENERGY"] = variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"] +
                                           variables_["MP2 SAME-SPIN CORRELATION ENERGY"] +
                                           variables_["MP2 SINGLES ENERGY"];
    variables_["MP2 TOTAL ENERGY"] = variables_["SCF TOTAL ENERGY"] + variables_["MP2 CORRELATION ENERGY"];

    variables_["SCS-MP2 CORRELATION ENERGY"] = 6.0/5.0 * variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"] +
                                               1.0/3.0 * variables_["MP2 SAME-SPIN CORRELATION ENERGY"] +
                                                         variables_["MP2 SINGLES ENERGY"];
    variables_["SCS-MP2 TOTAL ENERGY"] = variables_["SCF TOTAL ENERGY"] + variables_["SCS-MP2 CORRELATION ENERGY"];
    variables_["CUSTOM SCS-MP2 CORRELATION ENERGY"] = oss_ * variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"] +
                                                      sss_ * variables_["MP2 SAME-SPIN CORRELATION ENERGY"] +
                                                             variables_["MP2 SINGLES ENERGY"];
    variables_["CUSTOM SCS-MP2 TOTAL ENERGY"] = variables_["SCF TOTAL ENERGY"] + variables_["CUSTOM SCS-MP2 CORRELATION ENERGY"];

    outfile->Printf("\t-----------------------------------------------------------\n");
    outfile->Printf("\t ==================> DF-MP2 Energies <==================== \n");
    outfile->Printf("\t-----------------------------------------------------------\n");
    outfile->Printf("\t %-25s = %24.16f [Eh]\n", "Reference Energy", variables_["SCF TOTAL ENERGY"]);
    outfile->Printf("\t %-25s = %24.16f [Eh]\n", "Singles Energy", variables_["MP2 SINGLES ENERGY"]);
    outfile->Printf("\t %-25s = %24.16f [Eh]\n", "Same-Spin Energy", variables_["MP2 SAME-SPIN CORRELATION ENERGY"]);
    outfile->Printf("\t %-25s = %24.16f [Eh]\n", "Opposite-Spin Energy",
                    variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"]);
    outfile->Printf("\t %-25s = %24.16f [Eh]\n", "Correlation Energy", variables_["MP2 CORRELATION ENERGY"]);
    outfile->Printf("\t %-25s = %24.16f [Eh]\n", "Total Energy", variables_["MP2 TOTAL ENERGY"]);
    outfile->Printf("\t-----------------------------------------------------------\n");
    outfile->Printf("\t ================> DF-SCS-MP2 Energies <================== \n");
    outfile->Printf("\t-----------------------------------------------------------\n");
    outfile->Printf("\t %-25s = %24.16f [-]\n", "SCS Same-Spin Scale", sss_);
    outfile->Printf("\t %-25s = %24.16f [-]\n", "SCS Opposite-Spin Scale", oss_);
    outfile->Printf("\t %-25s = %24.16f [Eh]\n", "SCS Same-Spin Energy",
                    sss_ * variables_["MP2 SAME-SPIN CORRELATION ENERGY"]);
    outfile->Printf("\t %-25s = %24.16f [Eh]\n", "SCS Opposite-Spin Energy",
                    oss_ * variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"]);
    outfile->Printf("\t %-25s = %24.16f [Eh]\n", "SCS Correlation Energy", variables_["SCS-MP2 CORRELATION ENERGY"]);
    outfile->Printf("\t %-25s = %24.16f [Eh]\n", "SCS Total Energy", variables_["SCS-MP2 TOTAL ENERGY"]);
    outfile->Printf("\t-----------------------------------------------------------\n");
    outfile->Printf("\n");
}

void DFMP2::print_gradients() {
    std::vector<std::string> gradient_terms;
    gradient_terms.push_back("Nuclear");
    gradient_terms.push_back("Kinetic");
    gradient_terms.push_back("Potential");
    gradient_terms.push_back("Overlap");
    gradient_terms.push_back("Coulomb");
    gradient_terms.push_back("Exchange");
    gradient_terms.push_back("Correlation");
    gradient_terms.push_back("Total");

    if (print_ > 1) {
        for (int i = 0; i < gradient_terms.size(); i++) {
            if (gradients_.count(gradient_terms[i])) {
                gradients_[gradient_terms[i]]->print_atom_vector();
            }
        }
    } else {
        gradients_["Total"]->print_atom_vector();
    }
}

RDFMP2::RDFMP2(SharedWavefunction ref_wfn, Options& options, std::shared_ptr<PSIO> psio)
    : DFMP2(ref_wfn, options, psio) {
    common_init();
}
RDFMP2::~RDFMP2() {}
void RDFMP2::common_init() {
    Cfocc_ = Ca_subset("AO", "FROZEN_OCC");
    Caocc_ = Ca_subset("AO", "ACTIVE_OCC");
    Cavir_ = Ca_subset("AO", "ACTIVE_VIR");
    Cfvir_ = Ca_subset("AO", "FROZEN_VIR");

    eps_focc_ = epsilon_a_subset("AO", "FROZEN_OCC");
    eps_aocc_ = epsilon_a_subset("AO", "ACTIVE_OCC");
    eps_avir_ = epsilon_a_subset("AO", "ACTIVE_VIR");
    eps_fvir_ = epsilon_a_subset("AO", "FROZEN_VIR");

#ifdef USING_cuEST
    use_cuest_ = options_.get_bool("USE_CUEST");
    if (use_cuest_) {
        cuest_common::ensure_cuest_initialized();
    }
#endif
}
void RDFMP2::print_header() {
    int nthread = 1;
#ifdef _OPENMP
    nthread = Process::environment.get_n_threads();
#endif

    outfile->Printf("\t --------------------------------------------------------\n");
    outfile->Printf("\t                          DF-MP2                         \n");
    outfile->Printf("\t      2nd-Order Density-Fitted Moller-Plesset Theory     \n");
    outfile->Printf("\t              RMP2 Wavefunction, %3d Threads             \n", nthread);
    outfile->Printf("\t                                                         \n");
    outfile->Printf("\t        Rob Parrish, Justin Turney, Andy Simmonett,      \n");
    outfile->Printf("\t           Ed Hohenstein, and C. David Sherrill          \n");
    outfile->Printf("\t --------------------------------------------------------\n");
    outfile->Printf("\n");

    int focc = frzcpi_.sum();
    int fvir = frzvpi_.sum();
    int aocc = Caocc_->colspi()[0];
    int avir = Cavir_->colspi()[0];
    int occ = focc + aocc;
    int vir = fvir + avir;

    if (print_ >= 1) {
        outfile->Printf("   => Auxiliary Basis Set <=\n\n");
        ribasis_->print_by_level("outfile", print_);
    }

    outfile->Printf("\t --------------------------------------------------------\n");
    outfile->Printf("\t                 NBF = %5d, NAUX = %5d\n", basisset_->nbf(), ribasis_->nbf());
    outfile->Printf("\t --------------------------------------------------------\n");
    outfile->Printf("\t %7s %7s %7s %7s %7s %7s %7s\n", "CLASS", "FOCC", "OCC", "AOCC", "AVIR", "VIR", "FVIR");
    outfile->Printf("\t %7s %7d %7d %7d %7d %7d %7d\n", "PAIRS", focc, occ, aocc, avir, vir, fvir);
    outfile->Printf("\t --------------------------------------------------------\n\n");

#ifdef USING_cuEST
    if (!use_cuest_) return;

    const char* cuest_emulation = options_.get_bool("CUEST_MIXED_PRECISION") ? "enabled" : "disabled";
    const char* ints_mode = options_.get_bool("CUEST_INTS_DIRECT") ? "direct" : "default";

    outfile->Printf("\t -----------------------------\n");
    outfile->Printf("\t    GPU-Accelerated DF-MP2\n");
    outfile->Printf("\t   w/ NVIDIA cuEST & cuBLAS\n");
    outfile->Printf("\t -----------------------------\n");
    outfile->Printf("\t  Fixed-point emulation\n");
    outfile->Printf("\t    %-16s %8s\n", "cuEST:", cuest_emulation);
    outfile->Printf("\t    %-16s %8s\n", "cuBLAS:", "disabled");
    outfile->Printf("\t  3-index integrals\n");
    outfile->Printf("\t    %-16s %8s\n", "Mode:", ints_mode);
    outfile->Printf("\t  Reference J/K\n");
    outfile->Printf("\t    %-16s %8s\n", "Mode:", options_.get_str("SCF_TYPE") == "DIRECT" ? "exact" : "DF");
    outfile->Printf("\t -----------------------------\n\n");
#endif
}
void RDFMP2::form_Aia() {
    // ERI objects
    int nthread = 1;
#ifdef _OPENMP
    if (options_.get_int("DF_INTS_NUM_THREADS") == 0) {
        nthread = Process::environment.get_n_threads();
    } else {
        nthread = options_.get_int("DF_INTS_NUM_THREADS");
    }
#endif
    IntegralFactory factory(ribasis_, BasisSet::zero_ao_basis_set(), basisset_, basisset_);
    std::vector<std::shared_ptr<TwoBodyAOInt> > eri;
    std::vector<const double*> buffer;
    for (int thread = 0; thread < nthread; thread++) {
        eri.push_back(std::shared_ptr<TwoBodyAOInt>(factory.eri()));
        buffer.push_back(eri[thread]->buffer());
    }

    // Schwarz Sieve
    const auto& shell_pairs = eri[0]->shell_pairs();
    const size_t npairs = shell_pairs.size();

    // Sizing
    int nso = basisset_->nbf();
    int naux = ribasis_->nbf();
    int naocc = Caocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];
    int maxQ = ribasis_->max_function_per_shell();

    // Max block size in naux
    size_t Amn_cost_per_row = nso * (size_t)nso;
    size_t Ami_cost_per_row = nso * (size_t)naocc;
    size_t Aia_cost_per_row = naocc * (size_t)navir;
    size_t total_cost_per_row = Amn_cost_per_row + Ami_cost_per_row + Aia_cost_per_row;
    size_t doubles = ((size_t)(options_.get_double("DFMP2_MEM_FACTOR") * memory_ / 8L));
    size_t max_temp = doubles / (total_cost_per_row);
    int max_naux = (max_temp > (size_t)naux ? naux : max_temp);
    max_naux = (max_naux < maxQ ? maxQ : max_naux);

    // Block extents
    std::vector<int> block_Q_starts;
    int counter = 0;
    block_Q_starts.push_back(0);
    for (int Q = 0; Q < ribasis_->nshell(); Q++) {
        int nQ = ribasis_->shell(Q).nfunction();
        if (counter + nQ > max_naux) {
            counter = 0;
            block_Q_starts.push_back(Q);
        }
        counter += nQ;
    }
    block_Q_starts.push_back(ribasis_->nshell());
    // block_status(block_Q_starts, __FILE__,__LINE__);

    // Tensor blocks
    auto Amn = std::make_shared<Matrix>("(A|mn) Block", max_naux, nso * (size_t)nso);
    auto Ami = std::make_shared<Matrix>("(A|mi) Block", max_naux, nso * (size_t)naocc);
    auto Aia = std::make_shared<Matrix>("(A|ia) Block", max_naux, naocc * (size_t)navir);
    auto Amnp = Amn->pointer();
    auto Amip = Ami->pointer();
    auto Aiap = Aia->pointer();

    // C Matrices
    auto Caoccp = Caocc_->pointer();
    auto Cavirp = Cavir_->pointer();

    psio_->open(PSIF_DFMP2_AIA, PSIO_OPEN_NEW);
    psio_address next_AIA = PSIO_ZERO;

    // Loop over blocks of Qshell
    for (int block = 0; block < block_Q_starts.size() - 1; block++) {
        // Block sizing/offsets
        int Qstart = block_Q_starts[block];
        int Qstop = block_Q_starts[block + 1];
        int qoff = ribasis_->shell(Qstart).function_index();
        int nrows = (Qstop == ribasis_->nshell()
                         ? ribasis_->nbf() - ribasis_->shell(Qstart).function_index()
                         : ribasis_->shell(Qstop).function_index() - ribasis_->shell(Qstart).function_index());

        // Clear Amn for Schwarz sieve
        ::memset((void*)Amnp[0], '\0', sizeof(double) * nrows * nso * nso);

        // Compute TEI tensor block (A|mn)
        timer_on("DFMP2 (A|mn)");
#pragma omp parallel for schedule(dynamic) num_threads(nthread)
        for (long int QMN = 0L; QMN < (Qstop - Qstart) * (size_t)npairs; QMN++) {
            int thread = 0;
#ifdef _OPENMP
            thread = omp_get_thread_num();
#endif

            int Q = QMN / npairs + Qstart;
            int MN = QMN % npairs;

            auto pair = shell_pairs[MN];
            int M = pair.first;
            int N = pair.second;

            int nq = ribasis_->shell(Q).nfunction();
            int nm = basisset_->shell(M).nfunction();
            int nn = basisset_->shell(N).nfunction();

            int sq = ribasis_->shell(Q).function_index();
            int sm = basisset_->shell(M).function_index();
            int sn = basisset_->shell(N).function_index();

            eri[thread]->compute_shell(Q, 0, M, N);
            buffer[thread] = eri[thread]->buffer();

            for (int oq = 0; oq < nq; oq++) {
                for (int om = 0; om < nm; om++) {
                    for (int on = 0; on < nn; on++) {
                        Amnp[sq + oq - qoff][(om + sm) * nso + (on + sn)] =
                            Amnp[sq + oq - qoff][(on + sn) * nso + (om + sm)] =
                                buffer[thread][oq * nm * nn + om * nn + on];
                    }
                }
            }
        }
        timer_off("DFMP2 (A|mn)");

        // Compute (A|mi) tensor block (A|mn) C_ni
        timer_on("DFMP2 (A|mn)C_mi");
        C_DGEMM('N', 'N', nrows * (size_t)nso, naocc, nso, 1.0, Amnp[0], nso, Caoccp[0], naocc, 0.0, Amip[0], naocc);
        timer_off("DFMP2 (A|mn)C_mi");

        // Compute (A|ia) tensor block (A|ia) = (A|mi) C_ma
        timer_on("DFMP2 (A|mi)C_na");
#pragma omp parallel for
        for (int row = 0; row < nrows; row++) {
            C_DGEMM('T', 'N', naocc, navir, nso, 1.0, Amip[row], naocc, Cavirp[0], navir, 0.0, Aiap[row], navir);
        }
        timer_off("DFMP2 (A|mi)C_na");

        // Stripe (A|ia) out to disk
        timer_on("DFMP2 Aia Write");
        psio_->write(PSIF_DFMP2_AIA, "A(Q|ia)", (char*)Aiap[0], sizeof(double) * nrows * naocc * navir, next_AIA,
                     &next_AIA);
        timer_off("DFMP2 Aia Write");
    }

    psio_->close(PSIF_DFMP2_AIA, 1);
}
void RDFMP2::form_Bia() {
#ifdef USING_cuEST
    if (use_cuest_) {
        form_Bia_cuest();
        return;
    }
#endif
    SharedMatrix Jm12 = form_inverse_metric();
    apply_fitting(Jm12, PSIF_DFMP2_AIA, ribasis_->nbf(), Caocc_->colspi()[0] * (size_t)Cavir_->colspi()[0]);
}
#ifdef USING_cuEST
void RDFMP2::form_Bia_cuest() {
    size_t naocc = Caocc_->colspi()[0];
    size_t navir = Cavir_->colspi()[0];
    size_t naux = ribasis_->nbf();
    size_t nao = basisset_->nbf();

    cuest_common::print_memory_header();

    // Most likely to OOM here (DFIntPlanCreate) if NOT using integral direct
    auto mo_ints = std::make_shared<cuESTMOInts>(basisset_, ribasis_, options_, options_.get_bool("CUEST_INTS_DIRECT"));

    cuest_common::print_memory_row("Bia buffer", sizeof(double) * naux * naocc * navir, 0);

    // by this point the temporary DFIntPlan workspace has been freed
    CHECK_CUDA(cudaMalloc((void**) &Bia_, sizeof(double) * naux * naocc * navir));

    // cuEST needs Cleft & Cright as [nmo, nao]
    SharedMatrix CaoccT = Caocc_->transpose();
    SharedMatrix CavirT = Cavir_->transpose();

    double* d_Caocc = nullptr;
    double* d_Cavir = nullptr;

    cuest_common::print_memory_row("MO coefficients", 0, sizeof(double) * nao * (naocc + navir));

    CHECK_CUDA(cudaMalloc((void**) &d_Caocc, sizeof(double) * naocc * nao));
    CHECK_CUDA(cudaMalloc((void**) &d_Cavir, sizeof(double) * navir * nao));
    CHECK_CUDA(cudaMemcpy(d_Caocc, CaoccT->pointer()[0], sizeof(double) * naocc * nao, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Cavir, CavirT->pointer()[0], sizeof(double) * navir * nao, cudaMemcpyHostToDevice));

    // Most likely to OOM here (DFMOIntegralsCompute) if using integral direct
    mo_ints->compute_3c_ints({naocc}, {navir}, d_Caocc, d_Cavir, Bia_);

    CHECK_CUDA(cudaFree(d_Caocc));
    CHECK_CUDA(cudaFree(d_Cavir));
}
#endif
void RDFMP2::form_Bia_Cia() {
    SharedMatrix Jm12 = form_inverse_metric();
    apply_fitting(Jm12, PSIF_DFMP2_AIA, ribasis_->nbf(), Caocc_->colspi()[0] * (size_t)Cavir_->colspi()[0]);
    apply_fitting_grad(Jm12, PSIF_DFMP2_AIA, ribasis_->nbf(), Caocc_->colspi()[0] * (size_t)Cavir_->colspi()[0]);
}
void RDFMP2::form_Bia_transpose() {
    apply_B_transpose(PSIF_DFMP2_AIA, ribasis_->nbf(), Caocc_->colspi()[0], (size_t)Cavir_->colspi()[0]);
}
void RDFMP2::form_energy() {
#ifdef USING_cuEST
    if (use_cuest_) {
        form_energy_cuest();
        return;
    }
#endif
    // Energy registers
    double e_ss = 0.0;
    double e_os = 0.0;

    // Sizing
    int naocc = Caocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];
    int naux = ribasis_->nbf();

    // Thread considerations
    int nthread = 1;
#ifdef _OPENMP
    nthread = Process::environment.get_n_threads();
#endif

    // Memory
    size_t Iab_memory = navir * (size_t)navir;
    size_t Qa_memory = naux * (size_t)navir;
    size_t doubles = ((size_t)(options_.get_double("DFMP2_MEM_FACTOR") * memory_ / 8L));
    if (doubles < nthread * Iab_memory) {
        throw PSIEXCEPTION("DFMP2: Insufficient memory for Iab buffers. Reduce OMP Threads or increase memory.");
    }
    size_t remainder = doubles - nthread * Iab_memory;
    size_t max_i = remainder / (2L * Qa_memory);
    max_i = (max_i > naocc ? naocc : max_i);
    max_i = (max_i < 1L ? 1L : max_i);

    // Blocks
    std::vector<size_t> i_starts;
    i_starts.push_back(0L);
    for (size_t i = 0; i < naocc; i += max_i) {
        if (i + max_i >= naocc) {
            i_starts.push_back(naocc);
        } else {
            i_starts.push_back(i + max_i);
        }
    }
    // block_status(i_starts, __FILE__,__LINE__);

    // Tensor blocks
    auto Bia = std::make_shared<Matrix>("B(ia|Q)", max_i * (size_t)navir, naux);
    auto Bjb = std::make_shared<Matrix>("B(jb|Q)", max_i * (size_t)navir, naux);
    double** Biap = Bia->pointer();
    double** Bjbp = Bjb->pointer();

    std::vector<SharedMatrix> Iab;
    for (int i = 0; i < nthread; i++) {
        Iab.push_back(std::make_shared<Matrix>("Iab", navir, navir));
    }

    double* eps_aoccp = eps_aocc_->pointer();
    double* eps_avirp = eps_avir_->pointer();

    // Loop through pairs of blocks
    psio_->open(PSIF_DFMP2_AIA, PSIO_OPEN_OLD);
    psio_address next_BIA = PSIO_ZERO;
    for (int block_i = 0; block_i < i_starts.size() - 1; block_i++) {
        // Sizing
        size_t istart = i_starts[block_i];
        size_t istop = i_starts[block_i + 1];
        size_t ni = istop - istart;

        // Read iaQ chunk
        timer_on("DFMP2 Bia Read");
        next_BIA = psio_get_address(PSIO_ZERO, sizeof(double) * (istart * navir * naux));
        psio_->read(PSIF_DFMP2_AIA, "B(ia|Q)", (char*)Biap[0], sizeof(double) * (ni * navir * naux), next_BIA,
                    &next_BIA);
        timer_off("DFMP2 Bia Read");

        for (int block_j = 0; block_j <= block_i; block_j++) {
            // Sizing
            size_t jstart = i_starts[block_j];
            size_t jstop = i_starts[block_j + 1];
            size_t nj = jstop - jstart;

            // Read iaQ chunk (if unique)
            timer_on("DFMP2 Bia Read");
            if (block_i == block_j) {
                ::memcpy((void*)Bjbp[0], (void*)Biap[0], sizeof(double) * (ni * navir * naux));
            } else {
                next_BIA = psio_get_address(PSIO_ZERO, sizeof(double) * (jstart * navir * naux));
                psio_->read(PSIF_DFMP2_AIA, "B(ia|Q)", (char*)Bjbp[0], sizeof(double) * (nj * navir * naux), next_BIA,
                            &next_BIA);
            }
            timer_off("DFMP2 Bia Read");

#pragma omp parallel for schedule(dynamic) num_threads(nthread) reduction(+ : e_ss, e_os)
            for (long int ij = 0L; ij < ni * nj; ij++) {
                // Sizing
                size_t i = ij / nj + istart;
                size_t j = ij % nj + jstart;
                if (j > i) continue;

                double perm_factor = (i == j ? 1.0 : 2.0);

                // Which thread is this?
                int thread = 0;
#ifdef _OPENMP
                thread = omp_get_thread_num();
#endif
                double** Iabp = Iab[thread]->pointer();

                // Form the integral block (ia|jb) = (ia|Q)(Q|jb)
                C_DGEMM('N', 'T', navir, navir, naux, 1.0, Biap[(i - istart) * navir], naux, Bjbp[(j - jstart) * navir],
                        naux, 0.0, Iabp[0], navir);

                // Add the MP2 energy contributions
                for (int a = 0; a < navir; a++) {
                    for (int b = 0; b < navir; b++) {
                        double iajb = Iabp[a][b];
                        double ibja = Iabp[b][a];
                        double denom = -perm_factor / (eps_avirp[a] + eps_avirp[b] - eps_aoccp[i] - eps_aoccp[j]);

                        e_ss += (iajb * iajb - iajb * ibja) * denom;
                        e_os += (iajb * iajb) * denom;
                    }
                }
            }
        }
    }
    psio_->close(PSIF_DFMP2_AIA, 0);

    variables_["MP2 SAME-SPIN CORRELATION ENERGY"] = e_ss;
    variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"] = e_os;
}
#ifdef USING_cuEST
void RDFMP2::form_energy_cuest() {
    // Energy registers
    double e_ss = 0.0;
    double e_os = 0.0;

    // Sizing
    int naocc = Caocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];
    int naux = ribasis_->nbf();
    
    int naocc2 = naocc * naocc;
    int navir2 = navir * navir;

    cuest_common::print_memory_row("form energy scratch", 0, sizeof(double) * (3 * (size_t)navir2 + naocc + navir));
    outfile->Printf("\n");

    // allocate scratch buffers on GPU
    double* iajb = nullptr;
    double* ibja = nullptr;
    double* iajb_d = nullptr;
    
    CHECK_CUDA(cudaMalloc((void**) &iajb, sizeof(double) * navir2));
    CHECK_CUDA(cudaMalloc((void**) &ibja, sizeof(double) * navir2));
    CHECK_CUDA(cudaMalloc((void**) &iajb_d, sizeof(double) * navir2));

    // copy orbital energies to GPU
    double* deps_aocc = nullptr;
    double* deps_avir = nullptr;

    CHECK_CUDA(cudaMalloc((void**) &deps_aocc, sizeof(double) * naocc));
    CHECK_CUDA(cudaMalloc((void**) &deps_avir, sizeof(double) * navir));
    
    CHECK_CUDA(cudaMemcpy(deps_aocc, eps_aocc_->pointer(), sizeof(double) * naocc, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(deps_avir, eps_avir_->pointer(), sizeof(double) * navir, cudaMemcpyHostToDevice));
 
    for (int i = 0; i < naocc; i++) {
        for (int j = i; j < naocc; j++) {
            
            double iajb_term = 0.0;
            double ibja_term = 0.0;
            
            // For fixed i,j do (i a | j b) = sum_A B[A, i, a] * B[A, j, b] 
            C_DGEMM_CUBLAS(cublas_handle, true, false, navir, navir, naux,
                1.0, Bia_, i*navir, naocc*navir, Bia_, j*navir, naocc*navir, 0.0, iajb, navir);
    
            // (i a | j b) => (i b | j a)
            C_DGEAM_CUBLAS(cublas_handle, true, false, navir, navir, 
                1, iajb, navir, 0, nullptr, navir, ibja, navir);
    
            // form (i a | j b) / (eps[i] + eps[j] - eps[a] - eps[b])
            pair_amplitudes_ij(i, j, navir, iajb, deps_aocc, deps_avir, iajb_d, stream_handle);
    
            // costs a host sync each iteration (expensive in principle, negligble in practice) 
            C_DDOT_CUBLAS(cublas_handle, navir2, iajb, 0, 1, iajb_d, 0, 1, &iajb_term);
            C_DDOT_CUBLAS(cublas_handle, navir2, ibja, 0, 1, iajb_d, 0, 1, &ibja_term);
    
            // accumulate os & ss on the CPU
            double pair_prefactor = (i == j) ? 1.0 : 2.0;
            e_os += pair_prefactor * iajb_term;
            e_ss += pair_prefactor * (iajb_term - ibja_term);
        }
    }

    CHECK_CUDA(cudaFree((void*) Bia_));
    CHECK_CUDA(cudaFree((void*) iajb));
    CHECK_CUDA(cudaFree((void*) ibja));
    CHECK_CUDA(cudaFree((void*) iajb_d));

    CHECK_CUDA(cudaFree((void*) deps_aocc));
    CHECK_CUDA(cudaFree((void*) deps_avir));

    variables_["MP2 SAME-SPIN CORRELATION ENERGY"] = e_ss;
    variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"] = e_os;
}
// => cuEST gradient <= //
//
// Analytic DF-MP2 nuclear gradient, adapted from the CUDALibrarySamples mp2-grad-1 example. Equation numbers
// refer to the closed-shell expressions of Aikens et al., Theor Chem Acc 110, 233 (2003); doi:10.1007/s00214-003-0453-3.
// As in the example, the occupied indices are looped over one at a time so the ijab tensors are never stored.
//
// Orbitals are indexed [frozen occ | active occ | active vir | frozen vir], so occupied orbitals start at 0,
// virtuals at nocc, and the active virtuals are the first navir virtuals. The correlation quantities are fitted in
// DF_BASIS_MP2 and the separable (reference + orbital relaxation) quantities in DF_BASIS_SCF, and the two fitting
// bases are never resident on the device at the same time.
//
// All device matrices are row-major.

namespace {

// out = alpha (in + in^T) for a square matrix; out must be a separate buffer from in (no in-place)
void symmetrize(int n, double alpha, const double* in, double* out) {
    C_DGEAM_CUBLAS(cublas_handle, false, true, n, n, alpha, in, n, alpha, in, n, out, n);
}

// out [ncols, nrows] = in^T for in [nrows, ncols]; out must be a separate buffer from in (no in-place)
void transpose(int nrows, int ncols, const double* in, double* out) {
    // cuBLAS is column-major, so in looks like [ncols, nrows] to it and out like [nrows, ncols]
    C_DGEAM_CUBLAS(cublas_handle, true, false, nrows, ncols, 1.0, in, ncols, 0.0, nullptr, nrows, out, nrows);
}

// Largest block width w <= n whose buffers, A w^2 + B w doubles, plus cuEST's temporary workspace for a block of
// width w (if workspace is given), fit in 90% of the free device memory. The quadratic alone is the one psi4 solves
// for max_i / max_a in form_Pab / form_Pij, with device memory in place of memory_; the workspace is then fitted by
// shrinking w.
int device_block_size(int n, double A, double B, const char* label,
                      const std::function<size_t(int)>& workspace = nullptr) {
    size_t free_bytes = 0, total_bytes = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    double usable = 0.9 * (double)free_bytes;
    double doubles = usable / sizeof(double);
    int w = std::min((int)((-B + std::sqrt(B * B + 4.0 * A * doubles)) / (2.0 * A)), n);
    if (workspace) {
        while (w > 0 && sizeof(double) * (A * w * w + B * w) + workspace(w) > usable) {
            w = (w == 1) ? 0 : w - std::max(1, w / 8);
        }
    }
    if (w <= 0) {
        throw PSIEXCEPTION(std::string("DFMP2: not enough device memory for the ") + label + " blocks.");
    }
    return w;
}

// {0, w, 2w, ..., n}: the first index of every block of width w, followed by n
std::vector<int> block_starts(int n, int w) {
    std::vector<int> starts;
    for (int s = 0; s < n; s += w) starts.push_back(s);
    starts.push_back(n);
    return starts;
}

// X[A, r, c] = B[A, row0 + r, col0 + c] for r < nrows, c < ncols, with B stored [naux, ld_rows, ld_cols]
void gather_block(size_t naux, int ld_rows, int ld_cols, int row0, int nrows, int col0, int ncols, const double* B,
                  double* X) {
    cudaMemcpy3DParms params = {};
    params.srcPtr = make_cudaPitchedPtr((void*)B, sizeof(double) * ld_cols, ld_cols, ld_rows);
    params.srcPos = make_cudaPos(sizeof(double) * col0, row0, 0);
    params.dstPtr = make_cudaPitchedPtr((void*)X, sizeof(double) * ncols, ncols, nrows);
    params.dstPos = make_cudaPos(0, 0, 0);
    params.extent = make_cudaExtent(sizeof(double) * ncols, nrows, naux);
    params.kind = cudaMemcpyDeviceToDevice;
    CHECK_CUDA(cudaMemcpy3D(&params));
}

// out = C^T M C, taking an [nmo, nmo] MO-basis matrix to the AO basis; C is [nmo, nao]
void mo_to_ao(int nmo, int nao, const double* C, const double* M, double* out) {
    double* scratch = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &scratch, sizeof(double) * (size_t)nao * nmo));
    C_DGEMM_CUBLAS(cublas_handle, true, false, nao, nmo, nmo, 1.0, C, 0, nao, M, 0, nmo, 0.0, scratch, nmo);
    C_DGEMM_CUBLAS(cublas_handle, false, false, nao, nao, nmo, 1.0, scratch, 0, nmo, C, 0, nao, 0.0, out, nao);
    CHECK_CUDA(cudaFree(scratch));
}

}  // namespace

SharedMatrix RDFMP2::compute_gradient() {
    if (!use_cuest_) return DFMP2::compute_gradient();

    print_header();

    if (Caocc_->colspi()[0] == 0) {
        throw PSIEXCEPTION("There are no active occupied orbitals.");
    }
    if (Cavir_->colspi()[0] == 0) {
        throw PSIEXCEPTION("There are no active virtual orbitals.");
    }
    if (basisset_->has_ECP()) {
        throw PSIEXCEPTION("DFMP2: ECPs are not yet supported by the cuEST gradient.");
    }
    if (external_pot_ || perturb_h_) {
        throw PSIEXCEPTION("DFMP2: External potentials and perturbations are not yet supported by the cuEST gradient.");
    }

    timer_on("DFMP2 cuEST grad");
    form_gradient_cuest();
    timer_off("DFMP2 cuEST grad");

    print_energies();
    energy_ = variables_["MP2 TOTAL ENERGY"];

    if (options_.get_bool("ONEPDM")) {
        return std::make_shared<Matrix>("nullptr", 0, 0);
    }

    // Symmetrize the gradient to remove noise
    gradients_["Total"]->symmetrize_gradient(molecule_);

    print_gradients();

    return gradients_["Total"];
}
void RDFMP2::form_gradient_cuest() {
    // => Sizing <= //

    int nfocc = Cfocc_->colspi()[0];
    int naocc = Caocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];
    int nfvir = Cfvir_->colspi()[0];
    int nocc = nfocc + naocc;
    int nvir = navir + nfvir;
    int nmo = nocc + nvir;
    int nao = basisset_->nbf();
    int natom = molecule_->natom();

    auto jkbasis = get_basisset("DF_BASIS_SCF");
    size_t naux_ri = ribasis_->nbf();

    // => MO coefficients and orbital energies <= //

    // cuEST needs C as [nmo, nao]. The four orbital blocks are concatenated rather than taken from
    // Ca_subset("AO", "ALL"), which sorts by orbital energy and so only gives this ordering for an aufbau reference.
    SharedMatrix CT = linalg::horzcat({Cfocc_, Caocc_, Cavir_, Cfvir_})->transpose();
    auto eps = std::make_shared<Vector>("eps", nmo);
    int p = 0;
    for (const auto& eps_block : {eps_focc_, eps_aocc_, eps_avir_, eps_fvir_}) {
        for (int q = 0; q < eps_block->dim(); q++, p++) {
            eps->set(p, eps_block->get(q));
        }
    }

    double* d_C = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &d_C, sizeof(double) * (size_t)nmo * nao));
    double* d_eps = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &d_eps, sizeof(double) * nmo));
    CHECK_CUDA(cudaMemcpy(d_C, CT->pointer()[0], sizeof(double) * nmo * nao, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_eps, eps->pointer(), sizeof(double) * nmo, cudaMemcpyHostToDevice));

    const double* d_Cocc = d_C;

    // => Fitted MO integrals in the RI basis <= //

    // The occ-occ and occ-vir blocks go in as one batched transform so the AO three-center integrals are traversed
    // once, and come back packed back to back. The occ-vir block spans all virtuals, frozen ones included: the
    // amplitudes only use the active virtuals, but the Lagrangian needs the rest (Aikens 159, 182). The vir-vir block
    // is never formed whole; form_Pij_cuest builds it one virtual block at a time.
    timer_on("DFMP2 cuEST MO Ints");

    auto mo_ints_ri =
        std::make_shared<cuESTMOInts>(basisset_, ribasis_, options_, options_.get_bool("CUEST_INTS_DIRECT"));
    check_gradient_memory_cuest(*mo_ints_ri, false);

    size_t B_ri_size = naux_ri * ((size_t)nocc * nocc + (size_t)nocc * nvir);

    double* B_ri = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &B_ri, sizeof(double) * B_ri_size));
    double* C_left = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &C_left, sizeof(double) * (size_t)2 * nocc * nao));

    // C_left = [C_occ; C_occ], and the right coefficients [C_occ; C_vir] are d_C itself
    size_t occ_bytes = sizeof(double) * nocc * nao;
    CHECK_CUDA(cudaMemcpy(C_left, d_Cocc, occ_bytes, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(C_left + (size_t)nocc * nao, d_Cocc, occ_bytes, cudaMemcpyDeviceToDevice));

    mo_ints_ri->compute_3c_ints({(uint64_t)nocc, (uint64_t)nocc}, {(uint64_t)nocc, (uint64_t)nvir}, C_left, d_C,
                                B_ri);

    CHECK_CUDA(cudaFree(C_left));

    const double* B_oo = B_ri;
    const double* B_ov = B_oo + naux_ri * nocc * nocc;

    timer_off("DFMP2 cuEST MO Ints");

    // => Amplitudes, the correlation density, the Lagrangian and the RI derivative <= //

    // gamma3 is never stored whole: each amplitude pass finishes it one block at a time, and every block is used
    // at once by the terms that block can feed. The occupied pass takes 171, 181, 182 and 183; the virtual pass,
    // which forms the amplitudes again anyway for P_ij, rebuilds gamma3 by virtual blocks for 159.
    timer_on("DFMP2 cuEST Amplitudes");

    double* P_ij = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &P_ij, sizeof(double) * (size_t)naocc * naocc));
    CHECK_CUDA(cudaMemset(P_ij, 0, sizeof(double) * (size_t)naocc * naocc));
    double* P_ab = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &P_ab, sizeof(double) * (size_t)navir * navir));
    CHECK_CUDA(cudaMemset(P_ab, 0, sizeof(double) * (size_t)navir * navir));
    double* W_I_ij = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &W_I_ij, sizeof(double) * (size_t)nocc * nocc));
    CHECK_CUDA(cudaMemset(W_I_ij, 0, sizeof(double) * (size_t)nocc * nocc));
    double* W_I_ab = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &W_I_ab, sizeof(double) * (size_t)nvir * nvir));
    CHECK_CUDA(cudaMemset(W_I_ab, 0, sizeof(double) * (size_t)nvir * nvir));
    double* half_L_ai_NS = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &half_L_ai_NS, sizeof(double) * (size_t)nvir * nocc));
    CHECK_CUDA(cudaMemset(half_L_ai_NS, 0, sizeof(double) * (size_t)nvir * nocc));
    double* half_W_I_ai = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &half_W_I_ai, sizeof(double) * (size_t)nvir * nocc));
    CHECK_CUDA(cudaMemset(half_W_I_ai, 0, sizeof(double) * (size_t)nvir * nocc));
    double* G_ri = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &G_ri, sizeof(double) * (size_t)natom * 3));
    CHECK_CUDA(cudaMemset(G_ri, 0, sizeof(double) * (size_t)natom * 3));

    form_Pab_cuest(*mo_ints_ri, d_C, B_oo, B_ov, d_eps, P_ab, W_I_ij, W_I_ab, half_W_I_ai, G_ri);
    form_Pij_cuest(*mo_ints_ri, d_C, B_ov, d_eps, P_ij, half_L_ai_NS);

    // eq. (159)
    C_DAXPY_CUBLAS(cublas_handle, nvir * nocc, 1.0, half_W_I_ai, 1, half_L_ai_NS, 1);

    CHECK_CUDA(cudaFree(B_ri));
    // Release the RI plan before the JK one is built; reset() belongs to the shared_ptr, hence the "."
    mo_ints_ri.reset();

    timer_off("DFMP2 cuEST Amplitudes");

    // => Orbital relaxation <= //

    timer_on("DFMP2 cuEST Lagrangian");

    double* P_unrelaxed = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &P_unrelaxed, sizeof(double) * (size_t)nmo * nmo));
    CHECK_CUDA(cudaMemset(P_unrelaxed, 0, sizeof(double) * (size_t)nmo * nmo));
    double* scratch_mo = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &scratch_mo, sizeof(double) * (size_t)nmo * nmo));

    // eq. (177)
    symmetrize(naocc, 1.0, P_ij, scratch_mo);
    scatter_block(naocc, naocc, nmo, 1.0, scratch_mo, P_unrelaxed + (size_t)nfocc * nmo + nfocc, stream_handle);
    // eq. (178)
    symmetrize(navir, 1.0, P_ab, scratch_mo);
    scatter_block(navir, navir, nmo, 1.0, scratch_mo, P_unrelaxed + (size_t)nocc * nmo + nocc, stream_handle);

    CHECK_CUDA(cudaFree(P_ij));
    CHECK_CUDA(cudaFree(P_ab));

    // A frozen-active block of P_unrelaxed is a slice of a W_I block divided by an orbital energy difference,
    //     P[r, c] = W_I[r, c] / (eps[r] - eps[c]),   r frozen, c active,
    // so no iteration is needed. The slice is copied out contiguously, divided in place by apply_denominator (whose
    // "vir" energies index the rows and "occ" energies the columns), and written at (row, col) and transposed at
    // (col, row). Everything stays on the device.
    auto scatter_frozen_block = [&](int nrows, int ncols, const double* W_slice, int ld_W, const double* eps_rows,
                                    const double* eps_cols, int row, int col) {
        double* block = nullptr;
        CHECK_CUDA(cudaMalloc((void**) &block, sizeof(double) * (size_t)nrows * ncols));
        CHECK_CUDA(cudaMemcpy2D(block, sizeof(double) * ncols, W_slice, sizeof(double) * ld_W, sizeof(double) * ncols,
                                nrows, cudaMemcpyDeviceToDevice));
        apply_denominator(nrows, ncols, true, 1.0, 0.0, eps_cols, eps_rows, block, block, stream_handle);
        scatter_block(nrows, ncols, nmo, 1.0, block, P_unrelaxed + (size_t)row * nmo + col, stream_handle);
        transpose(nrows, ncols, block, scratch_mo);
        scatter_block(ncols, nrows, nmo, 1.0, scratch_mo, P_unrelaxed + (size_t)col * nmo + row, stream_handle);
        CHECK_CUDA(cudaFree(block));
    };

    if (nfocc) {
        // eq. (176)
        // Core-active block, P_Ki = 2 / (eps_i - eps_K) sum_jab T_ij^ab (Ka|jb) = W_I_ij[K, i] / (eps_K - eps_i),
        // since the sum is the K row of -W_I_ij (eq. 181)
        scatter_frozen_block(nfocc, naocc, W_I_ij + nfocc, nocc, d_eps, d_eps + nfocc, 0, nfocc);
    }

    if (nfvir) {
        // eq. (179)
        // Frozen virtual-active block, P_Ca = 2 / (eps_a - eps_C) sum_ijb T_ij^ab (iC|jb)
        //                                   = W_I_ab[C, a] / (eps_C - eps_a),
        // since the sum is the C row of -W_I_ab (eq. 182, whose first index runs over all virtuals)
        scatter_frozen_block(nfvir, navir, W_I_ab + (size_t)navir * nvir, nvir, d_eps + nocc + navir, d_eps + nocc,
                             nocc + navir, nocc);
    }

    // Only the OPDM was requested, and it should not be relaxed
    if (options_.get_bool("ONEPDM") && !options_.get_bool("OPDM_RELAX")) {
        store_opdm_cuest(P_unrelaxed, false);

        CHECK_CUDA(cudaFree(d_C));
        CHECK_CUDA(cudaFree(d_eps));
        CHECK_CUDA(cudaFree(G_ri));
        CHECK_CUDA(cudaFree(W_I_ij));
        CHECK_CUDA(cudaFree(W_I_ab));
        CHECK_CUDA(cudaFree(half_L_ai_NS));
        CHECK_CUDA(cudaFree(half_W_I_ai));
        CHECK_CUDA(cudaFree(P_unrelaxed));
        CHECK_CUDA(cudaFree(scratch_mo));
        timer_off("DFMP2 cuEST Lagrangian");
        return;
    }

    // From here on, the J/K builds and the separable TPDM are those of the reference. A DF reference uses the SCF's
    // own fitting basis, always cached: the J/K builds below need exchange, which an integral-direct DF plan cannot
    // do. An exact (SCF_TYPE DIRECT) reference uses exact J/K, with no 3-index tensor at all.
    bool exact_jk = options_.get_str("SCF_TYPE") == "DIRECT";
    auto mo_ints_jk = exact_jk ? std::make_shared<cuESTMOInts>(basisset_, options_)
                               : std::make_shared<cuESTMOInts>(basisset_, jkbasis, options_, false);
    check_gradient_memory_cuest(*mo_ints_jk, true);

    double* half_L_ai = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &half_L_ai, sizeof(double) * (size_t)nvir * nocc));

    // eq. (159)
    form_fock_response_cuest(mo_ints_jk, d_C, P_unrelaxed, half_L_ai);
    // eq. (159)
    C_DAXPY_CUBLAS(cublas_handle, nvir * nocc, 1.0, half_L_ai_NS, 1, half_L_ai, 1);

    CHECK_CUDA(cudaFree(half_L_ai_NS));

    timer_off("DFMP2 cuEST Lagrangian");

    // => Z-vector <= //

    // The z-vector equations are A P_ai = -L_ai; half_L_ai is negated in place
    timer_on("DFMP2 cuEST Z");

    outfile->Printf("\n");

    C_DSCAL_CUBLAS(cublas_handle, nvir * nocc, -1.0, half_L_ai, 1);
    double* minus_half_L_ai = half_L_ai;

    double* half_P_ai = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &half_P_ai, sizeof(double) * (size_t)nvir * nocc));

    // eq. (163)
    solve_z_vector_cuest(mo_ints_jk, d_C, d_eps, minus_half_L_ai, half_P_ai);

    CHECK_CUDA(cudaFree(minus_half_L_ai));

    timer_off("DFMP2 cuEST Z");

    // P_unrelaxed is not needed again, so the relaxed density is built in place
    double* P_mo = P_unrelaxed;
    // eq. (180)
    scatter_block(nvir, nocc, nmo, 1.0, half_P_ai, P_mo + (size_t)nocc * nmo, stream_handle);
    transpose(nvir, nocc, half_P_ai, scratch_mo);
    // eq. (180)
    scatter_block(nocc, nvir, nmo, 1.0, scratch_mo, P_mo + nocc, stream_handle);

    CHECK_CUDA(cudaFree(half_P_ai));

    store_opdm_cuest(P_mo, true);

    if (options_.get_bool("ONEPDM")) {
        // Shut everything down; only the OPDM was requested
        CHECK_CUDA(cudaFree(d_C));
        CHECK_CUDA(cudaFree(d_eps));
        CHECK_CUDA(cudaFree(G_ri));
        CHECK_CUDA(cudaFree(W_I_ij));
        CHECK_CUDA(cudaFree(W_I_ab));
        CHECK_CUDA(cudaFree(half_W_I_ai));
        CHECK_CUDA(cudaFree(P_mo));
        CHECK_CUDA(cudaFree(scratch_mo));
        return;
    }

    // => Generalized Fock and energy-weighted densities <= //

    timer_on("DFMP2 cuEST W");

    double* W_I_mo = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &W_I_mo, sizeof(double) * (size_t)nmo * nmo));
    CHECK_CUDA(cudaMemset(W_I_mo, 0, sizeof(double) * (size_t)nmo * nmo));
    // eq. (181)
    scatter_block(nocc, nocc, nmo, 1.0, W_I_ij, W_I_mo, stream_handle);
    // eq. (182)
    scatter_block(nvir, nvir, nmo, 1.0, W_I_ab, W_I_mo + (size_t)nocc * nmo + nocc, stream_handle);
    // eq. (183)
    transpose(nvir, nocc, half_W_I_ai, scratch_mo);
    scatter_block(nocc, nvir, nmo, 1.0, scratch_mo, W_I_mo + nocc, stream_handle);
    // eq. (183)
    scatter_block(nvir, nocc, nmo, 1.0, half_W_I_ai, W_I_mo + (size_t)nocc * nmo, stream_handle);

    CHECK_CUDA(cudaFree(W_I_ij));
    CHECK_CUDA(cudaFree(W_I_ab));
    CHECK_CUDA(cudaFree(half_W_I_ai));

    double* W_II_mo = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &W_II_mo, sizeof(double) * (size_t)nmo * nmo));
    // eq. (184), (185), (186)
    make_W(nmo, nocc, d_eps, P_mo, W_II_mo, stream_handle);
    C_DSCAL_CUBLAS(cublas_handle, nmo * nmo, -1.0, W_II_mo, 1);

    double* W_I_ao = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &W_I_ao, sizeof(double) * (size_t)nao * nao));
    double* W_II_ao = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &W_II_ao, sizeof(double) * (size_t)nao * nao));
    mo_to_ao(nmo, nao, d_C, W_I_mo, W_I_ao);
    double* P_ao = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &P_ao, sizeof(double) * (size_t)nao * nao));
    mo_to_ao(nmo, nao, d_C, W_II_mo, W_II_ao);
    mo_to_ao(nmo, nao, d_C, P_mo, P_ao);

    CHECK_CUDA(cudaFree(W_I_mo));
    CHECK_CUDA(cudaFree(W_II_mo));

    // p1 = C_occ^T C_occ
    double* p1 = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &p1, sizeof(double) * (size_t)nao * nao));
    C_DGEMM_CUBLAS(cublas_handle, true, false, nao, nao, nocc, 1.0, d_Cocc, 0, nao, d_Cocc, 0, nao, 0.0, p1, nao);

    // The reference energy-weighted density, W_hf = C_occ^T diag(eps_occ) C_occ
    double* W_hf = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &W_hf, sizeof(double) * (size_t)nao * nao));
    double* C_occ_scaled = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &C_occ_scaled, sizeof(double) * (size_t)nocc * nao));
    CHECK_CUDA(cudaMemcpy(C_occ_scaled, d_Cocc, occ_bytes, cudaMemcpyDeviceToDevice));
    scale_rows(nocc, nao, d_eps, C_occ_scaled, stream_handle);
    C_DGEMM_CUBLAS(cublas_handle, true, false, nao, nao, nocc, 1.0, d_Cocc, 0, nao, C_occ_scaled, 0, nao, 0.0, W_hf, nao);

    CHECK_CUDA(cudaFree(C_occ_scaled));

    // W_III = -p1 veff(2 P) p1
    double* veff = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &veff, sizeof(double) * (size_t)nao * nao));
    double* scratch_ao = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &scratch_ao, sizeof(double) * (size_t)nao * nao));
    double* W_III_ao = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &W_III_ao, sizeof(double) * (size_t)nao * nao));

    // scratch_mo = P + P^T, which form_veff_cuest averages back to the symmetric part of 2P
    symmetrize(nmo, 1.0, P_mo, scratch_mo);
    form_veff_cuest(mo_ints_jk, d_C, scratch_mo, veff);
    C_DGEMM_CUBLAS(cublas_handle, false, false, nao, nao, nao, 1.0, p1, 0, nao, veff, 0, nao, 0.0, scratch_ao, nao);
    // eq. (187)
    C_DGEMM_CUBLAS(cublas_handle, false, false, nao, nao, nao, -1.0, scratch_ao, 0, nao, p1, 0, nao, 0.0, W_III_ao, nao);

    CHECK_CUDA(cudaFree(veff));

    timer_off("DFMP2 cuEST W");

    // => Two-electron TPDM: reference plus the relaxed-density correction <= //

    double* G_jk = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &G_jk, sizeof(double) * (size_t)natom * 3));

    // eq. (190), (204) through the SCF J/K derivative, without the naux * nmo^2 MO integrals
    timer_on("DFMP2 cuEST JK Deriv Ints");

    form_separable_gradient_cuest(mo_ints_jk, d_C, P_mo, G_jk);

    CHECK_CUDA(cudaFree(P_mo));
    CHECK_CUDA(cudaFree(scratch_mo));

    timer_off("DFMP2 cuEST JK Deriv Ints");

    timer_on("DFMP2 cuEST 1e Deriv Ints");

    // D_total = P + 2 C_occ^T C_occ
    double* D_total_ao = P_ao;
    C_DAXPY_CUBLAS(cublas_handle, nao * nao, 2.0, p1, 1, D_total_ao, 1);

    double* G_T = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &G_T, sizeof(double) * (size_t)natom * 3));
    // eq. (24)
    mo_ints_jk->compute_kinetic_derivative(D_total_ao, G_T);

    // The potential is that of the nuclei, which cuEST wants as negated point charges
    auto Z = std::make_shared<Vector>("-Z", natom);
    for (int A = 0; A < natom; A++) {
        Z->set(A, -molecule_->Z(A));
    }
    Matrix xyz = molecule_->geometry();

    double* d_xyz = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &d_xyz, sizeof(double) * (size_t)natom * 3));
    double* d_Z = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &d_Z, sizeof(double) * natom));
    CHECK_CUDA(cudaMemcpy(d_xyz, xyz.pointer()[0], sizeof(double) * natom * 3, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Z, Z->pointer(), sizeof(double) * natom, cudaMemcpyHostToDevice));

    // The basis and charge derivatives come back separately and are simply summed
    double* G_V_basis = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &G_V_basis, sizeof(double) * (size_t)natom * 3));
    double* G_V_charge = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &G_V_charge, sizeof(double) * (size_t)natom * 3));
    // eq. (24)
    mo_ints_jk->compute_potential_derivative(natom, d_xyz, d_Z, D_total_ao, G_V_basis, G_V_charge);

    CHECK_CUDA(cudaFree(d_xyz));
    CHECK_CUDA(cudaFree(d_Z));

    // W = W_I + W_II - 2 W_hf + W_III
    double* W_ao = W_I_ao;
    C_DAXPY_CUBLAS(cublas_handle, nao * nao, 1.0, W_II_ao, 1, W_ao, 1);
    C_DAXPY_CUBLAS(cublas_handle, nao * nao, -2.0, W_hf, 1, W_ao, 1);
    C_DAXPY_CUBLAS(cublas_handle, nao * nao, 1.0, W_III_ao, 1, W_ao, 1);
    symmetrize(nao, 0.5, W_ao, scratch_ao);

    double* G_S = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &G_S, sizeof(double) * (size_t)natom * 3));
    // eq. (24)
    mo_ints_jk->compute_overlap_derivative(scratch_ao, G_S);
    outfile->Printf("\n");

    timer_off("DFMP2 cuEST 1e Deriv Ints");

    // => Gradient terms <= //

    std::vector<std::string> gradient_terms = {"Nuclear", "Core", "Overlap", "Coulomb", "Correlation"};

    gradients_["Nuclear"] = SharedMatrix(molecule_->nuclear_repulsion_energy_deriv1(dipole_field_strength_).clone());
    gradients_["Nuclear"]->set_name("Nuclear Gradient");

    size_t grad_bytes = sizeof(double) * natom * 3;

    // Core = kinetic + both potential parts, summed on the device before the copy back
    C_DAXPY_CUBLAS(cublas_handle, natom * 3, 1.0, G_V_basis, 1, G_T, 1);
    C_DAXPY_CUBLAS(cublas_handle, natom * 3, 1.0, G_V_charge, 1, G_T, 1);
    gradients_["Core"] = std::make_shared<Matrix>("Core Gradient", natom, 3);
    CHECK_CUDA(cudaMemcpy(gradients_["Core"]->pointer()[0], G_T, grad_bytes, cudaMemcpyDeviceToHost));

    gradients_["Overlap"] = std::make_shared<Matrix>("Overlap Gradient", natom, 3);
    CHECK_CUDA(cudaMemcpy(gradients_["Overlap"]->pointer()[0], G_S, grad_bytes, cudaMemcpyDeviceToHost));

    // As in cuESTJKGrad, the JK-fitted Coulomb and exchange gradients come back as one term
    gradients_["Coulomb"] = std::make_shared<Matrix>("Coulomb Gradient", natom, 3);
    CHECK_CUDA(cudaMemcpy(gradients_["Coulomb"]->pointer()[0], G_jk, grad_bytes, cudaMemcpyDeviceToHost));

    gradients_["Correlation"] = std::make_shared<Matrix>("Correlation Gradient", natom, 3);
    CHECK_CUDA(cudaMemcpy(gradients_["Correlation"]->pointer()[0], G_ri, grad_bytes, cudaMemcpyDeviceToHost));

    auto total = std::make_shared<Matrix>("Total Gradient", natom, 3);
    for (const auto& term : gradient_terms) {
        total->add(gradients_[term]);
    }
    gradients_["Total"] = total;

    // => Finalize <= //

    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUDA(cudaFree(d_eps));
    CHECK_CUDA(cudaFree(P_ao));
    CHECK_CUDA(cudaFree(p1));
    CHECK_CUDA(cudaFree(W_I_ao));
    CHECK_CUDA(cudaFree(W_II_ao));
    CHECK_CUDA(cudaFree(W_hf));
    CHECK_CUDA(cudaFree(W_III_ao));
    CHECK_CUDA(cudaFree(scratch_ao));
    CHECK_CUDA(cudaFree(G_ri));
    CHECK_CUDA(cudaFree(G_jk));
    CHECK_CUDA(cudaFree(G_T));
    CHECK_CUDA(cudaFree(G_V_basis));
    CHECK_CUDA(cudaFree(G_V_charge));
    CHECK_CUDA(cudaFree(G_S));
}
void RDFMP2::form_Pab_cuest(cuESTMOInts& ri_ints, const double* d_C, const double* B_oo, const double* B_ov,
                            const double* d_eps, double* P_ab, double* W_I_ij, double* W_I_ab, double* half_W_I_ai,
                            double* G_ri) {
    // The occupied-block pass of RDFMP2::form_Pab: for every pair of occupied blocks (I, J) the integrals
    // (ia|jb) with i in I, j in J and a, b over all active virtuals are formed, turned into t and T = 2t - t', and
    // contracted into P_ab, gamma3 and the energy. Each (I, J) block holds the exchange integrals (ib|ja) as well.
    // gamma3_I[A, i, a], i in I, only collects contributions from the I block, so it is finished after the J loop.
    // It is then used by every term that is a sum over its own occupied index or none, all with B_oo / B_ov:
    //     W_I_ij[p, k]   = -2 sum_Aa B[A, p, a] gamma3[A, k, a]      k in I
    //     W_I_ab[c, b]   = -2 sum_Ai B[A, i, c] gamma3[A, i, b]      i in I, a partial sum
    //     half_W_I_ai[a, i] = -2 sum_Ak gamma3[A, k, a] B[A, k, i]  k in I, a partial sum
    // and the RI derivative, which is linear in gamma3, so the sum over I blocks is a sum of derivative calls.
    // gamma3 holds active occupied and active virtual indices only. The other index of each contraction runs over
    // its whole space: all occupied for W_I_ij and half_W_I_ai, all virtuals for W_I_ab. The frozen rows of W_I_ij
    // and W_I_ab are what give the frozen-core and frozen-virtual densities (176, 179).

    // Sizing
    int nfocc = Cfocc_->colspi()[0];
    int naocc = Caocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];
    int nfvir = Cfvir_->colspi()[0];
    int nocc = nfocc + naocc;
    int nvir = navir + nfvir;
    int nao = basisset_->nbf();
    int natom = molecule_->natom();
    size_t naux = ribasis_->nbf();

    const double* eps_aocc = d_eps + nfocc;
    const double* eps_avir = d_eps + nocc;
    const double* C_aocc = d_C + (size_t)nfocc * nao;
    const double* C_avir = d_C + (size_t)nocc * nao;

    // Two B blocks and gamma3_I of naux * (max_i navir), two amplitude blocks of (max_i navir)^2, and the
    // derivative's workspace for a block of max_i occupieds
    int max_i = device_block_size(naocc, 2.0 * navir * navir, 3.0 * navir * naux, "P_ab", [&](int w) {
        return ri_ints.query_3c_derivative({(uint64_t)w}, {(uint64_t)navir});
    });
    std::vector<int> i_starts = block_starts(naocc, max_i);
    size_t nIv = (size_t)max_i * navir;

    double* Bia = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &Bia, sizeof(double) * naux * nIv));
    double* Bjb = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &Bjb, sizeof(double) * naux * nIv));
    double* gamma3 = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &gamma3, sizeof(double) * naux * nIv));
    double* I = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &I, sizeof(double) * nIv * nIv));
    double* T = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &T, sizeof(double) * nIv * nIv));
    double* G_block = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &G_block, sizeof(double) * (size_t)natom * 3));

    double e_ss = 0.0;
    double e_os = 0.0;

    for (size_t block_i = 0; block_i + 1 < i_starts.size(); block_i++) {
        int istart = i_starts[block_i];
        int ni = i_starts[block_i + 1] - istart;

        // Bia[A, i, a] = B[A, nfocc + istart + i, a], active virtuals only
        gather_block(naux, nocc, nvir, nfocc + istart, ni, 0, navir, B_ov, Bia);
        // gamma3[A, i, a] for i in this block, packed as [naux, ni, navir]
        CHECK_CUDA(cudaMemset(gamma3, 0, sizeof(double) * naux * ni * navir));

        for (size_t block_j = 0; block_j + 1 < i_starts.size(); block_j++) {
            int jstart = i_starts[block_j];
            int nj = i_starts[block_j + 1] - jstart;

            const double* Bjb_block = Bia;
            if (block_i != block_j) {
                gather_block(naux, nocc, nvir, nfocc + jstart, nj, 0, navir, B_ov, Bjb);
                Bjb_block = Bjb;
            }

            // eq. (144)
            // I[(i, a), (j, b)] = (i a | j b) = sum_A B[A, i, a] B[A, j, b]
            C_DGEMM_CUBLAS(cublas_handle, true, false, ni * navir, nj * navir, naux,
                1.0, Bia, 0, ni * navir, Bjb_block, 0, nj * navir, 0.0, I, nj * navir);

            // eq. (144), eq. (1)
            // I becomes t, T = 2t - t', and the block's energy is accumulated
            block_amplitudes(ni, navir, nj, navir, false, eps_aocc + istart, eps_avir, eps_aocc + jstart, eps_avir,
                             I, T, &e_ss, &e_os, stream_handle);
            const double* t = I;

            // eq. (171)
            // gamma3[A, i, a] += sum_jb B[A, j, b] T[(i, a), (j, b)]
            C_DGEMM_CUBLAS(cublas_handle, false, true, naux, ni * navir, nj * navir,
                1.0, Bjb_block, 0, nj * navir, T, 0, nj * navir, 1.0, gamma3, ni * navir);

            // eq. (178)
            // P_ab += sum_icj t[(i, c), (j, a)] T[(i, c), (j, b)], symmetrized later
            C_DGEMM_CUBLAS(cublas_handle, true, false, navir, navir, ni * navir * nj,
                1.0, t, 0, navir, T, 0, navir, 1.0, P_ab, navir);
        }

        // gamma3 is final for i in this block
        timer_on("DFMP2 cuEST Lagrangian");
        for (size_t A = 0; A < naux; A++) {
            const double* B_oo_A = B_oo + A * nocc * nocc;
            const double* B_ov_A = B_ov + A * nocc * nvir;
            const double* gamma3_A = gamma3 + A * ni * navir;

            // eq. (181)
            // W_I_ij[p, k] += -2 sum_a B[A, p, a] gamma3[A, k, a], p occupied, k in this block, a active
            C_DGEMM_CUBLAS(cublas_handle, false, true, nocc, ni, navir,
                -2.0, B_ov_A, 0, nvir, gamma3_A, 0, navir, 1.0, W_I_ij + nfocc + istart, nocc);
            // eq. (183)
            // half_W_I_ai[a, i] += -2 sum_k gamma3[A, k, a] B[A, k, i], i occupied, k in this block, a active
            C_DGEMM_CUBLAS(cublas_handle, true, false, navir, nocc, ni,
                -2.0, gamma3_A, 0, navir, B_oo_A, (nfocc + istart) * nocc, nocc, 1.0, half_W_I_ai, nocc);
            // eq. (182)
            // W_I_ab[c, b] += -2 sum_i B[A, i, c] gamma3[A, i, b], c any virtual, i in this block, b active
            C_DGEMM_CUBLAS(cublas_handle, true, false, nvir, navir, ni,
                -2.0, B_ov_A, (nfocc + istart) * nvir, nvir, gamma3_A, 0, navir, 1.0, W_I_ab, nvir);
        }
        timer_off("DFMP2 cuEST Lagrangian");

        // eq. (171)
        // The non-separable TPDM lives entirely in the active occ-vir block. B_ia and B_ai are the same integrals,
        // so a single (ov) term with the TPDM doubled contributes what contracting both orderings would. gamma3 is
        // not needed after this block's derivative, so it is doubled in place.
        timer_on("DFMP2 cuEST MO Deriv Ints");
        C_DSCAL_CUBLAS(cublas_handle, naux * ni * navir, 2.0, gamma3, 1);
        ri_ints.compute_3c_derivative({(uint64_t)ni}, {(uint64_t)navir}, C_aocc + (size_t)istart * nao, C_avir,
                                      gamma3, G_block);
        C_DAXPY_CUBLAS(cublas_handle, natom * 3, 1.0, G_block, 1, G_ri, 1);
        timer_off("DFMP2 cuEST MO Deriv Ints");
    }

    CHECK_CUDA(cudaFree(Bia));
    CHECK_CUDA(cudaFree(Bjb));
    CHECK_CUDA(cudaFree(gamma3));
    CHECK_CUDA(cudaFree(I));
    CHECK_CUDA(cudaFree(T));
    CHECK_CUDA(cudaFree(G_block));

    variables_["MP2 SAME-SPIN CORRELATION ENERGY"] = e_ss;
    variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"] = e_os;
}
void RDFMP2::form_Pij_cuest(cuESTMOInts& ri_ints, const double* d_C, const double* B_ov, const double* d_eps,
                            double* P_ij, double* half_L_ai_NS) {
    // The virtual-block pass of RDFMP2::form_Pij: P_ij needs the amplitudes of every occupied pair at fixed a, b, so
    // they are formed a second time, now over pairs of virtual blocks (A, B) with all active occupieds. psi4 reads a
    // transposed copy B(ai|Q) for this; here the blocks are gathered from B_ov in their natural (i, a) order and
    // the integrals stored as I[(i, a), (j, b)], a in A, b in B. The exchange integral (ib|ja) = (ja|ib) is then
    // the element [(j, a), (i, b)] of the same block.
    //
    // The same amplitudes rebuild gamma3 by virtual blocks: gamma3_A[Q, i, a], a in A, is final after the B loop.
    // It feeds the one term that sums over the virtual index of gamma3 and needs B_vv,
    //     half_L_ai[c, k] = 2 sum_Qb B[Q, c, b] gamma3[Q, k, b],   c any virtual, b in A, a partial sum,
    // so only the rows (Q|b c), b in A, of B_vv are formed, one block at a time.

    // Sizing
    int nfocc = Cfocc_->colspi()[0];
    int naocc = Caocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];
    int nfvir = Cfvir_->colspi()[0];
    int nocc = nfocc + naocc;
    int nvir = navir + nfvir;
    int nao = basisset_->nbf();
    size_t naux = ribasis_->nbf();

    const double* eps_aocc = d_eps + nfocc;
    const double* eps_avir = d_eps + nocc;
    const double* C_vir = d_C + (size_t)nocc * nao;

    // Two B blocks and gamma3_A of naux * (naocc max_a), the B_vv rows of naux * max_a * nvir, two amplitude blocks
    // of (naocc max_a)^2, and the transform's workspace for the B_vv rows of max_a virtuals
    int max_a = device_block_size(navir, 2.0 * naocc * naocc, (3.0 * naocc + nvir) * naux, "P_ij", [&](int w) {
        return ri_ints.query_3c_ints({(uint64_t)w}, {(uint64_t)nvir});
    });
    std::vector<int> a_starts = block_starts(navir, max_a);
    size_t nVi = (size_t)max_a * naocc;

    double* Bia = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &Bia, sizeof(double) * naux * nVi));
    double* Bjb = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &Bjb, sizeof(double) * naux * nVi));
    double* gamma3 = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &gamma3, sizeof(double) * naux * nVi));
    double* B_vv = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &B_vv, sizeof(double) * naux * max_a * nvir));
    double* I = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &I, sizeof(double) * nVi * nVi));
    double* T = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &T, sizeof(double) * nVi * nVi));

    for (size_t block_a = 0; block_a + 1 < a_starts.size(); block_a++) {
        int astart = a_starts[block_a];
        int na = a_starts[block_a + 1] - astart;

        // Bia[A, i, a] = B[A, nfocc + i, astart + a], active occupieds only
        gather_block(naux, nocc, nvir, nfocc, naocc, astart, na, B_ov, Bia);
        // gamma3[A, i, a] for a in this block, packed as [naux, naocc, na]
        CHECK_CUDA(cudaMemset(gamma3, 0, sizeof(double) * naux * naocc * na));

        for (size_t block_b = 0; block_b + 1 < a_starts.size(); block_b++) {
            int bstart = a_starts[block_b];
            int nb = a_starts[block_b + 1] - bstart;

            const double* Bjb_block = Bia;
            if (block_a != block_b) {
                gather_block(naux, nocc, nvir, nfocc, naocc, bstart, nb, B_ov, Bjb);
                Bjb_block = Bjb;
            }

            // eq. (144)
            // I[(i, a), (j, b)] = (i a | j b) = sum_A B[A, i, a] B[A, j, b]
            C_DGEMM_CUBLAS(cublas_handle, true, false, naocc * na, naocc * nb, naux,
                1.0, Bia, 0, naocc * na, Bjb_block, 0, naocc * nb, 0.0, I, naocc * nb);

            // eq. (144)
            // I becomes t and T = 2t - t'; the energy was already taken in form_Pab_cuest
            block_amplitudes(naocc, na, naocc, nb, true, eps_aocc, eps_avir + astart, eps_aocc, eps_avir + bstart,
                             I, T, nullptr, nullptr, stream_handle);
            const double* t = I;

            // eq. (171)
            // gamma3[A, i, a] += sum_jb B[A, j, b] T[(i, a), (j, b)], the same T as in form_Pab_cuest
            C_DGEMM_CUBLAS(cublas_handle, false, true, naux, naocc * na, naocc * nb,
                1.0, Bjb_block, 0, naocc * nb, T, 0, naocc * nb, 1.0, gamma3, naocc * na);

            // eq. (177)
            // P_jk -= sum_aib t[(j, a), (i, b)] T[(k, a), (i, b)], symmetrized later. Rows (j, a) for fixed j are
            // contiguous, so t reads as a [naocc, na * naocc * nb] matrix. Summed over all block pairs this is
            // sum_iab t_ji^ab T_ki^ab = sum_iab t_ij^ab T_ik^ab, since t_ij^ab = t_ji^ba and T_ij^ab = T_ji^ba.
            C_DGEMM_CUBLAS(cublas_handle, false, true, naocc, naocc, na * naocc * nb,
                -1.0, t, 0, na * naocc * nb, T, 0, na * naocc * nb, 1.0, P_ij, naocc);
        }

        // gamma3 is final for a in this block
        timer_on("DFMP2 cuEST Lagrangian");

        // B_vv[Q, b, c] = (Q|b c), b in this block, c any virtual
        ri_ints.compute_3c_ints({(uint64_t)na}, {(uint64_t)nvir}, C_vir + (size_t)astart * nao, C_vir, B_vv);

        for (size_t A = 0; A < naux; A++) {
            const double* B_vv_A = B_vv + A * na * nvir;
            const double* gamma3_A = gamma3 + A * naocc * na;

            // eq. (159)
            // half_L_ai[c, k] += 2 sum_b B[A, b, c] gamma3[A, k, b], c any virtual, k active, b in this block
            C_DGEMM_CUBLAS(cublas_handle, true, true, nvir, naocc, na,
                2.0, B_vv_A, 0, nvir, gamma3_A, 0, na, 1.0, half_L_ai_NS + nfocc, nocc);
        }
        timer_off("DFMP2 cuEST Lagrangian");
    }

    CHECK_CUDA(cudaFree(Bia));
    CHECK_CUDA(cudaFree(Bjb));
    CHECK_CUDA(cudaFree(gamma3));
    CHECK_CUDA(cudaFree(B_vv));
    CHECK_CUDA(cudaFree(I));
    CHECK_CUDA(cudaFree(T));
}
void RDFMP2::form_veff_cuest(std::shared_ptr<cuESTMOInts> jk_ints, const double* d_C, const double* P_mo,
                             double* veff) {
    // As in RDFMP2::form_Z, the symmetric density is factored by Matrix::partial_square_root in the MO basis,
    //     P = sum_k lambda_k v_k v_k^T,   |lambda_k| >= DFMP2_P2_TOLERANCE,
    // and back-transformed, u_k = C^T v_k. psi4 hands the positive and negative parts to JK as two symmetric
    // densities and subtracts; the nonsymmetric exchange build takes the signed sum in one call, with
    // left rows lambda_k u_k and right rows u_k, so that left^T right = C^T P C.
    int nmo = Cfocc_->colspi()[0] + Caocc_->colspi()[0] + Cavir_->colspi()[0] + Cfvir_->colspi()[0];
    int nao = basisset_->nbf();
    double tolerance = options_.get_double("DFMP2_P2_TOLERANCE");

    double* P_sym = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &P_sym, sizeof(double) * (size_t)nmo * nmo));
    symmetrize(nmo, 0.5, P_mo, P_sym);

    if (jk_ints->exact_jk()) {
        // D = C^T P_sym C is symmetric, which is all the exact exchange build needs, so nothing is factored
        // (and DFMP2_P2_TOLERANCE, which only truncates the factors, does not apply)
        double* D = nullptr;
        CHECK_CUDA(cudaMalloc((void**) &D, sizeof(double) * (size_t)nao * nao));
        mo_to_ao(nmo, nao, d_C, P_sym, D);
        CHECK_CUDA(cudaFree(P_sym));

        jk_ints->compute_J(D, veff);
        double* K = nullptr;
        CHECK_CUDA(cudaMalloc((void**) &K, sizeof(double) * (size_t)nao * nao));
        jk_ints->compute_K_symmetric(D, K);
        C_DAXPY_CUBLAS(cublas_handle, nao * nao, -0.5, K, 1, veff, 1);

        CHECK_CUDA(cudaFree(D));
        CHECK_CUDA(cudaFree(K));
        return;
    }

    double* evals = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &evals, sizeof(double) * nmo));
    int* info = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &info, sizeof(int)));

    int lwork = 0;
    if (cusolverDnDsyevd_bufferSize(cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, nmo, P_sym,
                                    nmo, evals, &lwork) != CUSOLVER_STATUS_SUCCESS) {
        throw PSIEXCEPTION("DFMP2: cusolverDnDsyevd_bufferSize failed.");
    }
    double* work = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &work, sizeof(double) * lwork));
    if (cusolverDnDsyevd(cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, nmo, P_sym, nmo, evals,
                         work, lwork, info) != CUSOLVER_STATUS_SUCCESS) {
        throw PSIEXCEPTION("DFMP2: cusolverDnDsyevd failed.");
    }
    int info_h = 0;
    CHECK_CUDA(cudaMemcpy(&info_h, info, sizeof(int), cudaMemcpyDeviceToHost));
    if (info_h != 0) {
        throw PSIEXCEPTION("DFMP2: cusolverDnDsyevd did not converge.");
    }

    CHECK_CUDA(cudaFree(info));
    CHECK_CUDA(cudaFree(work));

    // The eigenvalues come back in ascending order, so the discarded ones (|lambda| < tolerance) are one contiguous
    // run [lo, hi), and the kept ones are [0, lo) (negative) and [hi, nmo).
    std::vector<double> evals_h(nmo);
    CHECK_CUDA(cudaMemcpy(evals_h.data(), evals, sizeof(double) * nmo, cudaMemcpyDeviceToHost));
    int lo = 0;
    while (lo < nmo && evals_h[lo] < 0.0 && std::fabs(evals_h[lo]) >= tolerance) lo++;
    int hi = lo;
    while (hi < nmo && std::fabs(evals_h[hi]) < tolerance) hi++;
    int nkeep = lo + (nmo - hi);

    if (nkeep == 0) {
        CHECK_CUDA(cudaMemset(veff, 0, sizeof(double) * (size_t)nao * nao));
        CHECK_CUDA(cudaFree(P_sym));
        CHECK_CUDA(cudaFree(evals));
        return;
    }

    // cuSOLVER leaves the eigenvectors as the columns of a column-major matrix, which read row-major is V^T,
    // so row k of P_sym is v_k. right = [V^T rows kept] C, the back-transformed vectors u_k.
    double* right = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &right, sizeof(double) * (size_t)nkeep * nao));
    double* lambda = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &lambda, sizeof(double) * nkeep));
    if (lo > 0) {
        C_DGEMM_CUBLAS(cublas_handle, false, false, lo, nao, nmo, 1.0, P_sym, 0, nmo, d_C, 0, nao, 0.0, right, nao);
        CHECK_CUDA(cudaMemcpy(lambda, evals, sizeof(double) * lo, cudaMemcpyDeviceToDevice));
    }
    if (hi < nmo) {
        C_DGEMM_CUBLAS(cublas_handle, false, false, nmo - hi, nao, nmo,
            1.0, P_sym, hi * nmo, nmo, d_C, 0, nao, 0.0, right + (size_t)lo * nao, nao);
        CHECK_CUDA(cudaMemcpy(lambda + lo, evals + hi, sizeof(double) * (nmo - hi), cudaMemcpyDeviceToDevice));
    }

    CHECK_CUDA(cudaFree(P_sym));
    CHECK_CUDA(cudaFree(evals));

    double* left = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &left, sizeof(double) * (size_t)nkeep * nao));
    CHECK_CUDA(cudaMemcpy(left, right, sizeof(double) * (size_t)nkeep * nao, cudaMemcpyDeviceToDevice));
    scale_rows(nkeep, nao, lambda, left, stream_handle);

    // J is built from the factored density as well, D = left^T right
    double* D = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &D, sizeof(double) * (size_t)nao * nao));
    C_DGEMM_CUBLAS(cublas_handle, true, false, nao, nao, nkeep, 1.0, left, 0, nao, right, 0, nao, 0.0, D, nao);
    jk_ints->compute_J(D, veff);

    double* K = D;
    jk_ints->compute_K_nonsymmetric(nkeep, left, right, K);
    C_DAXPY_CUBLAS(cublas_handle, nao * nao, -0.5, K, 1, veff, 1);

    CHECK_CUDA(cudaFree(right));
    CHECK_CUDA(cudaFree(lambda));
    CHECK_CUDA(cudaFree(left));
    CHECK_CUDA(cudaFree(D));
}
void RDFMP2::form_fock_response_cuest(std::shared_ptr<cuESTMOInts> jk_ints, const double* d_C, const double* P_mo,
                                      double* out) {
    // The z-vector right-hand side: the coupling of the unrelaxed density into the occupied-virtual block
    int nocc = Cfocc_->colspi()[0] + Caocc_->colspi()[0];
    int nvir = Cavir_->colspi()[0] + Cfvir_->colspi()[0];
    int nao = basisset_->nbf();

    double* v = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &v, sizeof(double) * (size_t)nao * nao));
    double* scratch = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &scratch, sizeof(double) * (size_t)nvir * nao));

    // eq. (158)
    form_veff_cuest(jk_ints, d_C, P_mo, v);
    C_DGEMM_CUBLAS(cublas_handle, false, false, nvir, nao, nao,
        1.0, d_C, nocc * nao, nao, v, 0, nao, 0.0, scratch, nao);
    C_DGEMM_CUBLAS(cublas_handle, false, true, nvir, nocc, nao,
        2.0, scratch, 0, nao, d_C, 0, nao, 0.0, out, nocc);

    CHECK_CUDA(cudaFree(v));
    CHECK_CUDA(cudaFree(scratch));
}
void RDFMP2::solve_z_vector_cuest(std::shared_ptr<cuESTMOInts> jk_ints, const double* d_C, const double* d_eps,
                                  const double* minus_L_ai, double* P_ai) {
    // The orbital Hessian is applied as in CPHFRHamiltonian::product (the CG solver behind RDFMP2::form_Z):
    //     (A x)_ai = (eps_a - eps_i) x_ai + [C_vir (4 J(D) - K(D) - K(D)^T) C_occ^T]_ai,   D = C_vir^T x C_occ
    // D is never diagonalized. It goes to the exchange build already factored, D = left^T right with
    // left = x^T C_vir and right = C_occ, both nocc rows. K + K^T comes out the same whichever index convention the
    // nonsymmetric build uses. J depends only on the symmetric part of D, which is what it is given. Every vector,
    // including the CG bookkeeping, stays on the device.
    int nocc = Cfocc_->colspi()[0] + Caocc_->colspi()[0];
    int nvir = Cavir_->colspi()[0] + Cfvir_->colspi()[0];
    int nao = basisset_->nbf();
    int nvo = nvir * nocc;

    double tolerance = options_.get_double("SOLVER_CONVERGENCE");
    int maxiter = options_.get_int("SOLVER_MAXITER");

    const double* eps_occ = d_eps;
    const double* eps_vir = d_eps + nocc;
    const double* d_Cocc = d_C;
    const double* d_Cvir = d_C + (size_t)nocc * nao;

    double* left = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &left, sizeof(double) * (size_t)nocc * nao));
    double* D = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &D, sizeof(double) * (size_t)nao * nao));
    double* D_sym = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &D_sym, sizeof(double) * (size_t)nao * nao));
    double* J = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &J, sizeof(double) * (size_t)nao * nao));
    double* K = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &K, sizeof(double) * (size_t)nao * nao));
    double* scratch = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &scratch, sizeof(double) * (size_t)nvir * nao));

    // eq. (163)
    auto hessian_vector = [&](const double* x, double* out) {
        // The exact J/K builds screen quartets by density-weighted Schwarz bounds against an absolute threshold, so
        // they are not exactly linear in D, and the error relative to the product grows as the CG vectors shrink.
        // The density is therefore built from the unit vector x / |x| and the two-electron part scaled back by |x|,
        //     C_vir G(D(x)) C_occ^T = |x| C_vir G(D(x / |x|)) C_occ^T,
        // which keeps the screening error at a fixed fraction of the product. The DF builds are exactly linear and
        // are left as they are.
        double x_scale = 1.0;
        if (jk_ints->exact_jk()) {
            C_DDOT_CUBLAS(cublas_handle, nvo, x, 0, 1, x, 0, 1, &x_scale);
            x_scale = std::sqrt(x_scale);
            if (x_scale == 0.0) {
                // A 0 = 0
                CHECK_CUDA(cudaMemset(out, 0, sizeof(double) * nvo));
                return;
            }
        }

        // left[i, m] = sum_a x[a, i] C_vir[a, m] / x_scale
        C_DGEMM_CUBLAS(cublas_handle, true, false, nocc, nao, nvir, 1.0 / x_scale, x, 0, nocc, d_Cvir, 0, nao, 0.0, left,
                       nao);
        // D = left^T C_occ = C_vir^T x C_occ
        C_DGEMM_CUBLAS(cublas_handle, true, false, nao, nao, nocc, 1.0, left, 0, nao, d_Cocc, 0, nao, 0.0, D, nao);
        symmetrize(nao, 0.5, D, D_sym);
        jk_ints->compute_J(D_sym, J);
        if (jk_ints->exact_jk()) {
            // The exact exchange build needs a symmetric density. With K(D)_pr = sum_qs (pq|rs) D_qs,
            //     K(D)^T_pr = K(D)_rp = sum_qs (rq|ps) D_qs = sum_qs (ps|rq) D_qs = sum_sq (pq|rs) D_sq = K(D^T)_pr,
            // using (rq|ps) = (ps|rq) and then renaming q <-> s. So K(D) + K(D)^T = K(D + D^T) = 2 K(D_sym).
            jk_ints->compute_K_symmetric(D_sym, K);

            // J <- 4 J - 2 K(D_sym)
            C_DSCAL_CUBLAS(cublas_handle, nao * nao, 4.0, J, 1);
            C_DAXPY_CUBLAS(cublas_handle, nao * nao, -2.0, K, 1, J, 1);
        } else {
            jk_ints->compute_K_nonsymmetric(nocc, left, d_Cocc, K);

            // J <- 4 J - (K + K^T); D is free again and holds K + K^T
            symmetrize(nao, 1.0, K, D);
            C_DSCAL_CUBLAS(cublas_handle, nao * nao, 4.0, J, 1);
            C_DAXPY_CUBLAS(cublas_handle, nao * nao, -1.0, D, 1, J, 1);
        }

        // out = x_scale C_vir J C_occ^T + (eps_a - eps_i) x
        C_DGEMM_CUBLAS(cublas_handle, false, false, nvir, nao, nao, 1.0, d_Cvir, 0, nao, J, 0, nao, 0.0, scratch, nao);
        C_DGEMM_CUBLAS(cublas_handle, false, true, nvir, nocc, nao, x_scale, scratch, 0, nao, d_Cocc, 0, nao, 0.0, out,
                       nocc);
        apply_denominator(nvir, nocc, false, 1.0, 1.0, eps_occ, eps_vir, x, out, stream_handle);
    };

    auto precondition = [&](const double* x, double* y) {
        apply_denominator(nvir, nocc, true, 1.0, 0.0, eps_occ, eps_vir, x, y, stream_handle);
    };

    double* r = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &r, sizeof(double) * nvo));
    double* p = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &p, sizeof(double) * nvo));
    double* zr = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &zr, sizeof(double) * nvo));
    double* Ap = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &Ap, sizeof(double) * nvo));

    precondition(minus_L_ai, P_ai);
    hessian_vector(P_ai, r);
    C_DSCAL_CUBLAS(cublas_handle, nvo, -1.0, r, 1);
    C_DAXPY_CUBLAS(cublas_handle, nvo, 1.0, minus_L_ai, 1, r, 1);
    precondition(r, p);

    double rz_old = 0.0;
    C_DDOT_CUBLAS(cublas_handle, nvo, r, 0, 1, p, 0, 1, &rz_old);

    // As in CGRSolver::check_convergence, the residual is measured relative to the right-hand side
    double b_norm = 0.0;
    C_DDOT_CUBLAS(cublas_handle, nvo, minus_L_ai, 0, 1, minus_L_ai, 0, 1, &b_norm);
    b_norm = std::sqrt(b_norm);

    outfile->Printf("  ==> Z-Vector Iterations (cuEST) <==\n\n");
    outfile->Printf("    %-4s %12s\n", "Iter", "|r| / |b|");

    bool converged = false;
    for (int iteration = 1; iteration <= maxiter; iteration++) {
        double r_norm = 0.0;
        C_DDOT_CUBLAS(cublas_handle, nvo, r, 0, 1, r, 0, 1, &r_norm);
        r_norm = std::sqrt(r_norm);
        // b = 0 has the solution 0, which the Jacobi guess already is
        double relative = b_norm > 0.0 ? r_norm / b_norm : 0.0;
        outfile->Printf("    %-4d %12.4e\n", iteration - 1, relative);
        if (relative < tolerance) {
            converged = true;
            break;
        }

        hessian_vector(p, Ap);

        double pAp = 0.0;
        C_DDOT_CUBLAS(cublas_handle, nvo, p, 0, 1, Ap, 0, 1, &pAp);
        double alpha = rz_old / pAp;

        C_DAXPY_CUBLAS(cublas_handle, nvo, alpha, p, 1, P_ai, 1);
        C_DAXPY_CUBLAS(cublas_handle, nvo, -alpha, Ap, 1, r, 1);
        precondition(r, zr);

        double rz_new = 0.0;
        C_DDOT_CUBLAS(cublas_handle, nvo, r, 0, 1, zr, 0, 1, &rz_new);

        C_DSCAL_CUBLAS(cublas_handle, nvo, rz_new / rz_old, p, 1);
        C_DAXPY_CUBLAS(cublas_handle, nvo, 1.0, zr, 1, p, 1);
        rz_old = rz_new;
    }
    outfile->Printf("\n");

    CHECK_CUDA(cudaFree(left));
    CHECK_CUDA(cudaFree(D));
    CHECK_CUDA(cudaFree(D_sym));
    CHECK_CUDA(cudaFree(J));
    CHECK_CUDA(cudaFree(K));
    CHECK_CUDA(cudaFree(scratch));
    CHECK_CUDA(cudaFree(r));
    CHECK_CUDA(cudaFree(p));
    CHECK_CUDA(cudaFree(zr));
    CHECK_CUDA(cudaFree(Ap));

    if (!converged) {
        throw PSIEXCEPTION("DFMP2: cuEST z-vector iterations did not converge.");
    }
}
void RDFMP2::form_separable_gradient_cuest(std::shared_ptr<cuESTMOInts> jk_ints, const double* d_C,
                                           const double* P_mo, double* G) {
    // The separable and reference TPDMs (Aikens 190, 204) combine to
    //     Gamma = P1_mn P2_ls - 1/2 P1_ml P2_ns,   P1 = P + 1/2 P_SCF,   P2 = P_SCF,
    // so their gradient is T = J^x[P1, P2] - 1/2 K^x[P1, P2], with
    //     J^x[X, Y] = sum X_mn (mn|ls)^x Y_ls,   K^x[X, Y] = sum X_mn (ml|ns)^x Y_ls.
    // cuestDFSymmetricDerivativeCompute only takes a density with itself, J^x[D, D] and K^x[D(n), D(n)] for
    // D(n) = L(n)^T L(n), so the cross terms are rewritten with
    //     J^x[X, Y] = 1/4 (J^x[X + Y] - J^x[X - Y]),   K^x[X, Y] = 1/2 (K^x[X + Y] - K^x[X] - K^x[Y]).
    // P2 = L_occ^T L_occ with L_occ = sqrt(2) C_occ. P1 is indefinite, so it is split by the sign of its eigenvalues,
    // P1 = L_pos^T L_pos - L_neg^T L_neg, and the K^x[P2] terms cancel between the two halves:
    //     T = 1/4 J^x[P1 + P2] - 1/4 (K^x[P1_pos + P2] + K^x[P1_neg])
    //       - 1/4 J^x[P1 - P2] + 1/4 (K^x[P1_pos] + K^x[P1_neg + P2]),
    // where stacking the rows of two factors, [L_X; L_Y], factors X + Y. One call takes one exchange scale for all of
    // its blocks, so the exchange terms are grouped by sign into two calls.
    // Nothing of size naux * nmo^2 is formed: the two calls work from the DF plan's cached integrals.
    int nocc = Cfocc_->colspi()[0] + Caocc_->colspi()[0];
    int nmo = nocc + Cavir_->colspi()[0] + Cfvir_->colspi()[0];
    int nao = basisset_->nbf();
    int natom = molecule_->natom();
    double tolerance = options_.get_double("DFMP2_P_TOLERANCE");

    // P1 = sym(P) + 1/2 P_SCF in the MO basis, and 1/2 P_SCF is 1 on the occupied diagonal
    double* P1 = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &P1, sizeof(double) * (size_t)nmo * nmo));
    symmetrize(nmo, 0.5, P_mo, P1);
    double* half_P_hf = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &half_P_hf, sizeof(double) * (size_t)nmo * nmo));
    CHECK_CUDA(cudaMemset(half_P_hf, 0, sizeof(double) * (size_t)nmo * nmo));
    set_diagonal(nocc, nmo, 1.0, half_P_hf, stream_handle);
    C_DAXPY_CUBLAS(cublas_handle, nmo * nmo, 1.0, half_P_hf, 1, P1, 1);
    CHECK_CUDA(cudaFree(half_P_hf));

    if (jk_ints->exact_jk()) {
        // The exact bilinear derivatives take the two densities as they are:
        //     cuestDirectCoulombBilinearDerivativeCompute:          sum D1_pq (pq|rs)^x D2_rs = J^x[D1, D2]
        //     cuestDirectSymmetricExchangeBilinearDerivativeCompute: sum D1_pq (pr|qs)^x D2_rs,
        // and with p = m, q = n, r = l the latter is sum D1_mn (ml|ns)^x D2_ls = K^x[D1, D2]. Both AO densities
        // are symmetric, as the exchange one requires. T = J^x[P1, P2] - 1/2 K^x[P1, P2].
        double* P1_ao = nullptr;
        CHECK_CUDA(cudaMalloc((void**) &P1_ao, sizeof(double) * (size_t)nao * nao));
        mo_to_ao(nmo, nao, d_C, P1, P1_ao);
        CHECK_CUDA(cudaFree(P1));

        // P2 = P_SCF = 2 C_occ^T C_occ
        double* P2_ao = nullptr;
        CHECK_CUDA(cudaMalloc((void**) &P2_ao, sizeof(double) * (size_t)nao * nao));
        C_DGEMM_CUBLAS(cublas_handle, true, false, nao, nao, nocc, 2.0, d_C, 0, nao, d_C, 0, nao, 0.0, P2_ao, nao);

        double* G_K = nullptr;
        CHECK_CUDA(cudaMalloc((void**) &G_K, sizeof(double) * (size_t)natom * 3));
        jk_ints->compute_J_bilinear_derivative(P1_ao, P2_ao, G);
        jk_ints->compute_K_bilinear_derivative(P1_ao, P2_ao, G_K);
        C_DAXPY_CUBLAS(cublas_handle, natom * 3, -0.5, G_K, 1, G, 1);

        CHECK_CUDA(cudaFree(G_K));
        CHECK_CUDA(cudaFree(P1_ao));
        CHECK_CUDA(cudaFree(P2_ao));
        return;
    }

    // D_plus / D_minus = C^T P1 C +/- P_SCF, with P_SCF = 2 C_occ^T C_occ
    double* D_plus = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &D_plus, sizeof(double) * (size_t)nao * nao));
    double* D_minus = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &D_minus, sizeof(double) * (size_t)nao * nao));
    mo_to_ao(nmo, nao, d_C, P1, D_plus);
    CHECK_CUDA(cudaMemcpy(D_minus, D_plus, sizeof(double) * (size_t)nao * nao, cudaMemcpyDeviceToDevice));
    C_DGEMM_CUBLAS(cublas_handle, true, false, nao, nao, nocc, 2.0, d_C, 0, nao, d_C, 0, nao, 1.0, D_plus, nao);
    C_DGEMM_CUBLAS(cublas_handle, true, false, nao, nao, nocc, -2.0, d_C, 0, nao, d_C, 0, nao, 1.0, D_minus, nao);

    // P1 = V diag(lambda) V^T, overwriting P1 with the eigenvectors (as in form_veff_cuest)
    double* evals = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &evals, sizeof(double) * nmo));
    int* info = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &info, sizeof(int)));
    int lwork = 0;
    if (cusolverDnDsyevd_bufferSize(cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, nmo, P1, nmo,
                                    evals, &lwork) != CUSOLVER_STATUS_SUCCESS) {
        throw PSIEXCEPTION("DFMP2: cusolverDnDsyevd_bufferSize failed.");
    }
    double* work = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &work, sizeof(double) * lwork));
    if (cusolverDnDsyevd(cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, nmo, P1, nmo, evals, work,
                         lwork, info) != CUSOLVER_STATUS_SUCCESS) {
        throw PSIEXCEPTION("DFMP2: cusolverDnDsyevd failed.");
    }
    int info_h = 0;
    CHECK_CUDA(cudaMemcpy(&info_h, info, sizeof(int), cudaMemcpyDeviceToHost));
    if (info_h != 0) {
        throw PSIEXCEPTION("DFMP2: cusolverDnDsyevd did not converge.");
    }
    CHECK_CUDA(cudaFree(info));
    CHECK_CUDA(cudaFree(work));

    // Ascending eigenvalues: kept negatives are [0, lo), discarded (|lambda| < tolerance) [lo, hi), kept positives
    // [hi, nmo). Row k of P1 is v_k (see form_veff_cuest), so the factor rows are sqrt|lambda_k| v_k^T C.
    std::vector<double> evals_h(nmo);
    CHECK_CUDA(cudaMemcpy(evals_h.data(), evals, sizeof(double) * nmo, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(evals));
    int lo = 0;
    while (lo < nmo && evals_h[lo] < 0.0 && std::fabs(evals_h[lo]) >= tolerance) lo++;
    int hi = lo;
    while (hi < nmo && std::fabs(evals_h[hi]) < tolerance) hi++;
    int nneg = lo;
    int npos = nmo - hi;

    std::vector<double> sqrt_abs(nmo);
    for (int k = 0; k < nmo; k++) sqrt_abs[k] = std::sqrt(std::fabs(evals_h[k]));
    double* d_sqrt_abs = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &d_sqrt_abs, sizeof(double) * nmo));
    CHECK_CUDA(cudaMemcpy(d_sqrt_abs, sqrt_abs.data(), sizeof(double) * nmo, cudaMemcpyHostToDevice));

    // L_pos, L_neg, L_occ as rows [n, nao]
    size_t nfac = (size_t)npos + nneg + nocc;
    double* L = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &L, sizeof(double) * nfac * nao));
    double* L_pos = L;
    double* L_neg = L_pos + (size_t)npos * nao;
    double* L_occ = L_neg + (size_t)nneg * nao;
    if (npos > 0) {
        C_DGEMM_CUBLAS(cublas_handle, false, false, npos, nao, nmo, 1.0, P1, hi * nmo, nmo, d_C, 0, nao, 0.0,
                       L_pos, nao);
        scale_rows(npos, nao, d_sqrt_abs + hi, L_pos, stream_handle);
    }
    if (nneg > 0) {
        C_DGEMM_CUBLAS(cublas_handle, false, false, nneg, nao, nmo, 1.0, P1, 0, nmo, d_C, 0, nao, 0.0, L_neg, nao);
        scale_rows(nneg, nao, d_sqrt_abs, L_neg, stream_handle);
    }
    CHECK_CUDA(cudaMemcpy(L_occ, d_C, sizeof(double) * (size_t)nocc * nao, cudaMemcpyDeviceToDevice));
    C_DSCAL_CUBLAS(cublas_handle, nocc * nao, std::sqrt(2.0), L_occ, 1);

    CHECK_CUDA(cudaFree(P1));
    CHECK_CUDA(cudaFree(d_sqrt_abs));

    // Call 1 blocks [L_pos; L_occ], [L_neg]. Call 2 blocks [L_pos], [L_neg; L_occ], which is L as stored.
    double* L1 = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &L1, sizeof(double) * nfac * nao));
    CHECK_CUDA(cudaMemcpy(L1, L_pos, sizeof(double) * (size_t)npos * nao, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(L1 + (size_t)npos * nao, L_occ, sizeof(double) * (size_t)nocc * nao,
                          cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(L1 + (size_t)(npos + nocc) * nao, L_neg, sizeof(double) * (size_t)nneg * nao,
                          cudaMemcpyDeviceToDevice));

    // cuEST rejects empty blocks, and an empty factor contributes nothing
    std::vector<uint64_t> blocks1 = {(uint64_t)(npos + nocc)};
    if (nneg > 0) blocks1.push_back((uint64_t)nneg);
    std::vector<uint64_t> blocks2;
    if (npos > 0) blocks2.push_back((uint64_t)npos);
    blocks2.push_back((uint64_t)(nneg + nocc));

    double* G1 = nullptr;
    CHECK_CUDA(cudaMalloc((void**) &G1, sizeof(double) * (size_t)natom * 3));

    // RECOMPUTE avoids extra allocations and leaves the plan usable for the second call; OVERWRITE avoids them too but
    // leaves the plan unusable, so it is only for the last use of the JK plan.
    jk_ints->compute_jk_derivative(0.25, D_plus, -0.25, blocks1, L1,
                                   CUEST_DFSYMMETRICDERIVATIVECOMPUTE_MEMORY_POLICY_RECOMPUTE, G1);
    jk_ints->compute_jk_derivative(-0.25, D_minus, 0.25, blocks2, L,
                                   CUEST_DFSYMMETRICDERIVATIVECOMPUTE_MEMORY_POLICY_OVERWRITE, G);
    C_DAXPY_CUBLAS(cublas_handle, natom * 3, 1.0, G1, 1, G, 1);

    CHECK_CUDA(cudaFree(G1));
    CHECK_CUDA(cudaFree(L1));
    CHECK_CUDA(cudaFree(L));
    CHECK_CUDA(cudaFree(D_plus));
    CHECK_CUDA(cudaFree(D_minus));
}
void RDFMP2::check_gradient_memory_cuest(const cuESTMOInts& ints, bool jk) {
    // Each step's peak is the sum of the buffers live at its worst point, as allocated in form_gradient_cuest and
    // the helpers it calls, plus cuEST's temporary workspace from its own workspace queries. Only buffers allocated
    // after the plan count: everything allocated before it (the plan included) is already out of cudaMemGetInfo's
    // free memory. Buffers freed during a step but allocated before the plan are counted as still held, which errs
    // high by at most a few nmo^2.
    size_t nfocc = Cfocc_->colspi()[0];
    size_t naocc = Caocc_->colspi()[0];
    size_t navir = Cavir_->colspi()[0];
    size_t nfvir = Cfvir_->colspi()[0];
    size_t nocc = nfocc + naocc;
    size_t nvir = navir + nfvir;
    size_t nmo = nocc + nvir;
    size_t nao = basisset_->nbf();
    size_t natom = molecule_->natom();
    const size_t d = sizeof(double);

    std::vector<std::pair<std::string, size_t>> steps;

    if (!jk) {
        size_t naux = ribasis_->nbf();
        size_t B = naux * (nocc * nocc + nocc * nvir);
        size_t P = naocc * naocc + navir * navir;
        size_t W = nocc * nocc + nvir * nvir + 2 * nvir * nocc;
        // form_Pab / form_Pij size their blocks to the free memory (device_block_size); a block of width 1 is the least
        // they can run with. Occupied pass: Bia, Bjb, gamma3, I, T, G_block and the derivative's workspace. Virtual
        // pass: Bia, Bjb, gamma3, B_vv rows, I, T and the B_vv transform's workspace.
        size_t occ_block =
            d * (3 * navir * naux + 2 * navir * navir + 3 * natom) + ints.query_3c_derivative({1}, {navir});
        size_t vir_block = d * ((3 * naocc + nvir) * naux + 2 * naocc * naocc) + ints.query_3c_ints({1}, {nvir});

        // B_ri, C_left
        steps.push_back({"RI MO ints", d * (B + 2 * nocc * nao) + ints.query_3c_ints({nocc, nocc}, {nocc, nvir})});
        // + P_ij, P_ab, W_I_ij, W_I_ab, half_L_ai_NS, half_W_I_ai, G_ri
        size_t live = d * (B + P + W + 3 * natom);
        steps.push_back({"Occupied pass (min)", live + occ_block});
        steps.push_back({"Virtual pass (min)", live + vir_block});
    } else if (ints.exact_jk()) {
        size_t qJK = std::max(ints.query_J(), ints.query_K_symmetric());

        // form_veff_cuest, exact: P_sym, D and mo_to_ao's [nao, nmo] scratch, then D, K and the J or K workspace
        size_t veff = std::max(d * (nmo * nmo + nao * nao + nao * nmo), d * 2 * nao * nao + qJK);

        // v, scratch, half_L_ai
        steps.push_back({"Fock response", d * (nao * nao + nvir * nao + nvir * nocc) + veff});
        // half_L_ai, half_P_ai; left, D, D_sym, J, K, scratch; r, p, zr, Ap
        steps.push_back({"Z-vector",
                         d * (2 * nvir * nocc + nocc * nao + 4 * nao * nao + nvir * nao + 4 * nvir * nocc) + qJK});

        if (!options_.get_bool("ONEPDM")) {
            // W_I_ao, W_II_ao, P_ao, p1, W_hf, veff, scratch_ao, W_III_ao
            steps.push_back({"W terms", d * 8 * nao * nao + veff});

            // form_separable_gradient_cuest, exact. Live: the seven AO matrices left once veff is released, P_mo
            // and scratch_mo, then P1, P1_ao, P2_ao and G_K, plus mo_to_ao's scratch or a derivative's workspace
            size_t live = d * (7 * nao * nao + 2 * nmo * nmo + nmo * nmo + 2 * nao * nao + 3 * natom);
            size_t work = std::max({d * nao * nmo, ints.query_J_bilinear_derivative(),
                                    ints.query_K_bilinear_derivative()});
            steps.push_back({"Separable gradient", live + work});
        }
    } else {
        // The exchange queries need the cached plan; an integral-direct one rejects them
        size_t qJ = ints.query_J();
        size_t qK_occ = ints.query_K_nonsymmetric(nocc);

        // form_veff_cuest at full rank (nkeep = nmo): the eigensolve (P_sym, evals, cuSOLVER's work, bounded by
        // LAPACK's dsyevd lwork 1 + 6n + 2n^2), then the factors (right, lambda, P_sym), then left, right, D and
        // the J or K workspace
        size_t lwork = 1 + 6 * nmo + 2 * nmo * nmo;
        size_t veff =
            std::max({d * (nmo * nmo + nmo + lwork), d * (nmo * nmo + nmo + nmo * nao + nmo),
                      d * (2 * nmo * nao + nmo + nao * nao) + std::max(qJ, ints.query_K_nonsymmetric(nmo))});

        // v, scratch, half_L_ai
        steps.push_back({"Fock response", d * (nao * nao + nvir * nao + nvir * nocc) + veff});
        // half_L_ai, half_P_ai; left, D, D_sym, J, K, scratch; r, p, zr, Ap
        steps.push_back({"Z-vector",
                         d * (2 * nvir * nocc + nocc * nao + 4 * nao * nao + nvir * nao + 4 * nvir * nocc) +
                             std::max(qJ, qK_occ)});

        if (!options_.get_bool("ONEPDM")) {
            // W_I_ao, W_II_ao, P_ao, p1, W_hf, veff, scratch_ao, W_III_ao
            steps.push_back({"W terms", d * 8 * nao * nao + veff});
        }

        if (!options_.get_bool("ONEPDM")) {
            // form_separable_gradient_cuest. Live: the seven AO matrices left once veff is released, P_mo and
            // scratch_mo, then D_plus, D_minus, the factors L and L1 (nfac rows each) and G1. The eigensolve before the
            // calls needs less. With DFMP2_P_TOLERANCE = 0 (default) no eigenvalue is dropped, so
            // nfac = npos + nneg + nocc = nmo + nocc; the split into npos / nneg is not known before the eigensolve,
            // so the blocks are sized as if nneg = 0. Calls as in form_separable_gradient_cuest.
            size_t nfac = nmo + nocc;
            size_t live = d * (7 * nao * nao + 2 * nmo * nmo + 2 * nao * nao + 2 * nfac * nao + 3 * natom);
            size_t call1 = ints.query_jk_derivative(0.25, -0.25, {nmo + nocc},
                                                    CUEST_DFSYMMETRICDERIVATIVECOMPUTE_MEMORY_POLICY_RECOMPUTE);
            size_t call2 = ints.query_jk_derivative(-0.25, 0.25, {nmo, nocc},
                                                    CUEST_DFSYMMETRICDERIVATIVECOMPUTE_MEMORY_POLICY_OVERWRITE);
            steps.push_back({"Separable gradient", live + std::max(call1, call2)});
        }
    }

    // Leave room for what the estimate does not see: cuBLAS / cuSOLVER workspaces, the one-electron plan, small
    // per-call buffers, and allocator fragmentation
    const double usable_fraction = 0.9;
    const double gib = cuest_common::bytes_per_gib;
    size_t free_bytes = 0, total_bytes = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    size_t usable = (size_t)(usable_fraction * free_bytes);

    const char* fit = jk ? "JK" : "RI";
    bool direct = ints.integral_direct();
    const char* mode = ints.exact_jk() ? "exact" : (direct ? "integral-direct" : "cached");

    outfile->Printf("\n  ==> cuEST %s Gradient Memory, %s [GiB] <==\n\n", fit, mode);
    outfile->Printf("    Usable: %.3f\n\n", usable / gib);
    outfile->Printf("    %-20s %12s\n", "Step", "Peak");
    outfile->Printf("    %-20s %12s\n", "--------------------", "----------");
    const std::pair<std::string, size_t>* worst = nullptr;
    for (const auto& step : steps) {
        outfile->Printf("    %-20s %12.3f%s\n", step.first.c_str(), step.second / gib,
                        step.second > usable ? "  *" : "");
        if (!worst || step.second > worst->second) worst = &step;
    }
    outfile->Printf("\n");

    if (worst && worst->second > usable) {
        char msg[512];
        snprintf(msg, sizeof(msg),
                 "DFMP2: the cuEST gradient will not fit in device memory. The %s step \"%s\" needs %.3f GiB on top "
                 "of the %s plan, and %.3f GiB is usable.%s",
                 fit, worst->first.c_str(), worst->second / gib, mode, usable / gib,
                 (jk || options_.get_bool("CUEST_INTS_DIRECT")) ? "" : " Try integral-direct mode (set cuest_ints_direct true).");
        throw PSIEXCEPTION(msg);
    }
}
void RDFMP2::store_opdm_cuest(const double* d_P_mo, bool relaxed) {
    int nocc = Cfocc_->colspi()[0] + Caocc_->colspi()[0];
    int nmo = nocc + Cavir_->colspi()[0] + Cfvir_->colspi()[0];

    auto Dtemp = std::make_shared<Matrix>("P_pq", nmo, nmo);
    CHECK_CUDA(cudaMemcpy(Dtemp->pointer()[0], d_P_mo, sizeof(double) * nmo * nmo, cudaMemcpyDeviceToHost));

    // Scale the OPDM so it's no longer spin-summed
    Dtemp->scale(0.5);

    // Add in the reference density
    for (int i = 0; i < nocc; ++i) Dtemp->add(i, i, 1.0);

    if (relaxed) {
        Ca_ = std::make_shared<Matrix>("DF-MP2 Natural Orbitals", nsopi_, nmopi_);
        epsilon_a_ = std::make_shared<Vector>("DF-MP2 NO Occupations", nmopi_);
        Da_ = std::make_shared<Matrix>("DF-MP2 relaxed density", nsopi_, nsopi_);
    } else {
        Ca_ = std::make_shared<Matrix>("DF-MP2 (unrelaxed) Natural Orbitals", nsopi_, nmopi_);
        epsilon_a_ = std::make_shared<Vector>("DF-MP2 (unrelaxed) NO Occupations", nmopi_);
        Da_ = std::make_shared<Matrix>("DF-MP2 unrelaxed density", nsopi_, nsopi_);
    }

    compute_opdm_and_nos(Dtemp, Da_, Ca_, epsilon_a_);
    Cb_ = Ca_;
    epsilon_b_ = epsilon_a_;
    Db_ = Da_;
}
#endif  // USING_cuEST
void RDFMP2::form_Pab() {
    // Energy registers
    double e_ss = 0.0;
    double e_os = 0.0;

    // Sizing
    int naux = ribasis_->nbf();
    int naocc = Caocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];

    // Thread considerations
    int nthread = 1;
#ifdef _OPENMP
    nthread = Process::environment.get_n_threads();
#endif

    // Memory
    size_t doubles = static_cast<size_t>(options_.get_double("DFMP2_MEM_FACTOR") * memory_ / 8L);
    doubles -= static_cast<double>(navir) * static_cast<double>(navir);
    double C = -(double)doubles;
    double B = 4.0 * navir * naux;
    double A = 2.0 * navir * (double)navir;

    int max_i = (int)((-B + sqrt(B * B - 4.0 * A * C)) / (2.0 * A));
    if (max_i <= 0) {
        throw PSIEXCEPTION("Not enough memory in DFMP2");
    }
    max_i = (max_i <= 0 ? 1 : max_i);
    max_i = (max_i > naocc ? naocc : max_i);

    // Blocks
    std::vector<size_t> i_starts;
    i_starts.push_back(0L);
    for (size_t i = 0; i < naocc; i += max_i) {
        if (i + max_i >= naocc) {
            i_starts.push_back(naocc);
        } else {
            i_starts.push_back(i + max_i);
        }
    }
    // block_status(i_starts, __FILE__,__LINE__);

    // 2-Index Tensor blocks
    auto Pab = std::make_shared<Matrix>("P_ab", navir, navir);
    auto Pabp = Pab->pointer();

    // 3-Index Tensor blocks
    auto Bia = std::make_shared<Matrix>("B(ia|Q)", max_i * (size_t)navir, naux);
    auto Bjb = std::make_shared<Matrix>("B(jb|Q)", max_i * (size_t)navir, naux);
    auto Gia = std::make_shared<Matrix>("Gia", max_i * (size_t)navir, naux);
    auto Cjb = std::make_shared<Matrix>("C(jb|Q)", max_i * (size_t)navir, naux);

    auto Biap = Bia->pointer();
    auto Bjbp = Bjb->pointer();
    auto Giap = Gia->pointer();
    auto Cjbp = Cjb->pointer();

    // 4-index Tensor blocks
    auto I = std::make_shared<Matrix>("I", max_i * (size_t)navir, max_i * (size_t)navir);
    auto T = std::make_shared<Matrix>("T", max_i * (size_t)navir, max_i * (size_t)navir);
    auto Ip = I->pointer();
    auto Tp = T->pointer();

    size_t nIv = max_i * (size_t)navir;

    auto eps_aoccp = eps_aocc_->pointer();
    auto eps_avirp = eps_avir_->pointer();

    // Loop through pairs of blocks
    psio_address next_QIA = PSIO_ZERO;
    psio_->open(PSIF_DFMP2_AIA, PSIO_OPEN_OLD);
    for (int block_i = 0; block_i < i_starts.size() - 1; block_i++) {
        // Sizing
        size_t istart = i_starts[block_i];
        size_t istop = i_starts[block_i + 1];
        size_t ni = istop - istart;

        // Read iaQ chunk
        timer_on("DFMP2 Bia Read");
        next_QIA = psio_get_address(PSIO_ZERO, sizeof(double) * (istart * navir * naux));
        psio_->read(PSIF_DFMP2_AIA, "B(ia|Q)", (char*)Biap[0], sizeof(double) * (ni * navir * naux), next_QIA,
                    &next_QIA);
        timer_off("DFMP2 Bia Read");

        // Zero Gamma for current ia
        Gia->zero();

        for (int block_j = 0; block_j < i_starts.size() - 1; block_j++) {
            // Sizing
            size_t jstart = i_starts[block_j];
            size_t jstop = i_starts[block_j + 1];
            size_t nj = jstop - jstart;

            // Read iaQ chunk (if unique)
            timer_on("DFMP2 Bia Read");
            if (block_i == block_j) {
                ::memcpy((void*)Bjbp[0], (void*)Biap[0], sizeof(double) * (ni * navir * naux));
            } else {
                next_QIA = psio_get_address(PSIO_ZERO, sizeof(double) * (jstart * navir * naux));
                psio_->read(PSIF_DFMP2_AIA, "B(ia|Q)", (char*)Bjbp[0], sizeof(double) * (nj * navir * naux), next_QIA,
                            &next_QIA);
            }
            timer_off("DFMP2 Bia Read");

            // Read iaC chunk
            timer_on("DFMP2 Cia Read");
            next_QIA = psio_get_address(PSIO_ZERO, sizeof(double) * (jstart * navir * naux));
            psio_->read(PSIF_DFMP2_AIA, "C(ia|Q)", (char*)Cjbp[0], sizeof(double) * (nj * navir * naux), next_QIA,
                        &next_QIA);
            timer_off("DFMP2 Cia Read");

            // Form the integrals (ia|jb) = B_ia^Q B_jb^Q
            timer_on("DFMP2 I");
            C_DGEMM('N', 'T', ni * (size_t)navir, nj * (size_t)navir, naux, 1.0, Biap[0], naux, Bjbp[0], naux, 0.0,
                    Ip[0], nIv);
            timer_off("DFMP2 I");

            timer_on("DFMP2 T2");
// Form the T amplitudes t_ia^jb = [2(ia|jb) - (ib|ja)] / (e_a + e_b - e_i - e_j)
// Form the I amplitudes I_ia^jb = (ia|jb) / (e_a + e_b - e_i - e_j);
// Form the energy contributions
#pragma omp parallel for schedule(dynamic) num_threads(nthread) reduction(+ : e_ss, e_os)
            for (long int ij = 0L; ij < ni * nj; ij++) {
                // Sizing
                size_t i_local = ij / nj;
                size_t j_local = ij % nj;
                size_t i = i_local + istart;
                size_t j = j_local + jstart;

                // Add the MP2 energy contributions and form the T amplitudes in place
                for (int a = 0; a < navir; a++) {
                    for (int b = 0; b <= a; b++) {
                        double iajb = Ip[i_local * navir + a][j_local * navir + b];
                        double ibja = Ip[i_local * navir + b][j_local * navir + a];
                        double denom = -1.0 / (eps_avirp[a] + eps_avirp[b] - eps_aoccp[i] - eps_aoccp[j]);
                        Tp[i_local * navir + a][j_local * navir + b] = denom * (2.0 * iajb - ibja);
                        Tp[i_local * navir + b][j_local * navir + a] = denom * (2.0 * ibja - iajb);
                        Ip[i_local * navir + a][j_local * navir + b] = denom * (iajb);
                        Ip[i_local * navir + b][j_local * navir + a] = denom * (ibja);

                        e_ss += (iajb * iajb - iajb * ibja) * denom;
                        e_os += (iajb * iajb) * denom;

                        if (a != b) {
                            e_ss += (ibja * ibja - ibja * iajb) * denom;
                            e_os += (ibja * ibja) * denom;
                        }
                    }
                }
            }
            timer_off("DFMP2 T2");

            // DEFINITION: G(ia|Q) = t^ab_ij C(jb|Q)
            // Eq. 22 (spin-summed case of Eq. 2) of DiStasio.
            // The three-index intermediate that is contracted against derivatives of A integrals.
            // Also used to construct the two-index intermediate contracted against metric derivatives.
            timer_on("DFMP2 G");
            C_DGEMM('N', 'N', ni * (size_t)navir, naux, nj * (size_t)navir, 2.0, Tp[0], nIv, Cjbp[0], naux, 1.0,
                    Giap[0], naux);
            timer_off("DFMP2 G");

            // Sort the gimp column blocks, if gimp occurred. The idea is to get a contiguous iajb tensor
            if (nj != max_i) {
                size_t counter = 0L;
                for (long int ind = 0L; ind < ni * (size_t)navir; ind++) {
                    ::memmove((void*)&Tp[0][counter], (void*)Tp[ind], sizeof(double) * nj * (size_t)navir);
                    ::memmove((void*)&Ip[0][counter], (void*)Ip[ind], sizeof(double) * nj * (size_t)navir);
                    counter += nj * (size_t)navir;
                }
            }

            // DEFINITION: P_ab := + 1/2 t^ac_ij t^bc_ij
            // Eq. 8 of DiStasio summed over both spin cases. We use spin-adapted intermediates.
            // The *2 in DGEMM accounts for spin summation. The /2 in Eq. 8 is accounted for when defining T and I.
            // This quantity is more commonly known as the Virt/Virt pure correlation OPDM.
            timer_on("DFMP2 Pab");
            C_DGEMM('T', 'N', navir, navir, ni * (size_t)nj * navir, 2.0, Tp[0], navir, Ip[0], navir, 1.0, Pabp[0],
                    navir);
            timer_off("DFMP2 Pab");
        }

        // Write iaG chunk
        timer_on("DFMP2 Gia Write");
        next_QIA = psio_get_address(PSIO_ZERO, sizeof(double) * (istart * navir * naux));
        psio_->write(PSIF_DFMP2_AIA, "G(ia|Q)", (char*)Giap[0], sizeof(double) * (ni * navir * naux), next_QIA,
                     &next_QIA);
        timer_off("DFMP2 Gia Write");
    }

    psio_->write_entry(PSIF_DFMP2_AIA, "P_ab", (char*)Pabp[0], sizeof(double) * navir * navir);

    psio_->close(PSIF_DFMP2_AIA, 1);

    variables_["MP2 SAME-SPIN CORRELATION ENERGY"] = e_ss;
    variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"] = e_os;
}
void RDFMP2::form_Pij() {
    // Energy registers
    double e_ss = 0.0;
    double e_os = 0.0;

    // Sizing
    int naux = ribasis_->nbf();
    int naocc = Caocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];

    // Thread considerations
    int nthread = 1;
#ifdef _OPENMP
    nthread = Process::environment.get_n_threads();
#endif

    // Memory
    size_t doubles = static_cast<size_t>(options_.get_double("DFMP2_MEM_FACTOR") * memory_ / 8L);
    doubles -= naocc * naocc;
    double C = -(double)doubles;
    double B = 2.0 * naocc * naux;
    double A = 2.0 * naocc * (double)naocc;

    int max_a = (int)((-B + sqrt(B * B - 4.0 * A * C)) / (2.0 * A));
    if (max_a <= 0) {
        throw PSIEXCEPTION("Not enough memory in DFMP2");
    }

    max_a = (max_a > navir ? navir : max_a);

    // Blocks
    std::vector<size_t> a_starts;
    a_starts.push_back(0L);
    for (size_t a = 0; a < navir; a += max_a) {
        if (a + max_a >= navir) {
            a_starts.push_back(navir);
        } else {
            a_starts.push_back(a + max_a);
        }
    }
    // block_status(a_starts, __FILE__,__LINE__);

    // 2-Index Tensor blocks
    auto Pij = std::make_shared<Matrix>("P_ij", naocc, naocc);
    auto Pijp = Pij->pointer();

    // 3-Index Tensor blocks
    auto Bia = std::make_shared<Matrix>("B(ia|Q)", max_a * (size_t)naocc, naux);
    auto Bjb = std::make_shared<Matrix>("B(jb|Q)", max_a * (size_t)naocc, naux);

    auto Biap = Bia->pointer();
    auto Bjbp = Bjb->pointer();

    // 4-index Tensor blocks
    auto I = std::make_shared<Matrix>("I", max_a * (size_t)naocc, max_a * (size_t)naocc);
    auto T = std::make_shared<Matrix>("T", max_a * (size_t)naocc, max_a * (size_t)naocc);
    auto Ip = I->pointer();
    auto Tp = T->pointer();

    size_t nVi = max_a * (size_t)naocc;

    auto eps_aoccp = eps_aocc_->pointer();
    auto eps_avirp = eps_avir_->pointer();

    // Loop through pairs of blocks
    psio_address next_BAI = PSIO_ZERO;
    psio_->open(PSIF_DFMP2_AIA, PSIO_OPEN_OLD);
    for (int block_a = 0; block_a < a_starts.size() - 1; block_a++) {
        // Sizing
        size_t astart = a_starts[block_a];
        size_t astop = a_starts[block_a + 1];
        size_t na = astop - astart;

        // Read iaQ chunk
        timer_on("DFMP2 Bai Read");
        next_BAI = psio_get_address(PSIO_ZERO, sizeof(double) * (astart * naocc * naux));
        psio_->read(PSIF_DFMP2_AIA, "B(ai|Q)", (char*)Biap[0], sizeof(double) * (na * naocc * naux), next_BAI,
                    &next_BAI);
        timer_off("DFMP2 Bai Read");

        for (int block_b = 0; block_b < a_starts.size() - 1; block_b++) {
            // Sizing
            size_t bstart = a_starts[block_b];
            size_t bstop = a_starts[block_b + 1];
            size_t nb = bstop - bstart;

            // Read iaQ chunk (if unique)
            timer_on("DFMP2 Qai Read");
            if (block_a == block_b) {
                ::memcpy((void*)Bjbp[0], (void*)Biap[0], sizeof(double) * (na * naocc * naux));
            } else {
                next_BAI = psio_get_address(PSIO_ZERO, sizeof(double) * (bstart * naocc * naux));
                psio_->read(PSIF_DFMP2_AIA, "B(ai|Q)", (char*)Bjbp[0], sizeof(double) * (nb * naocc * naux), next_BAI,
                            &next_BAI);
            }
            timer_off("DFMP2 Qai Read");

            // Form the integrals (ia|jb) = B_ia^Q B_jb^Q
            timer_on("DFMP2 I");
            C_DGEMM('N', 'T', na * (size_t)naocc, nb * (size_t)naocc, naux, 1.0, Biap[0], naux, Bjbp[0], naux, 0.0,
                    Ip[0], nVi);
            timer_off("DFMP2 I");

            timer_on("DFMP2 T2");
// Form the T amplitudes t_ia^jb = [2(ia|jb) - (ib|ja)] / (e_a + e_b - e_i - e_j)
// Form the I amplitudes I_ia^jb = (ia|jb) / (e_a + e_b - e_i - e_j);
// Form the energy contributions
#pragma omp parallel for schedule(dynamic) num_threads(nthread) reduction(+ : e_ss, e_os)
            for (long int ab = 0L; ab < na * nb; ab++) {
                // Sizing
                size_t a_local = ab / nb;
                size_t b_local = ab % nb;
                size_t a = a_local + astart;
                size_t b = b_local + bstart;

                // Add the MP2 energy contributions and form the T amplitudes in place
                for (int i = 0; i < naocc; i++) {
                    for (int j = 0; j <= i; j++) {
                        double iajb = Ip[a_local * naocc + i][b_local * naocc + j];
                        double ibja = Ip[a_local * naocc + j][b_local * naocc + i];
                        double denom = -1.0 / (eps_avirp[a] + eps_avirp[b] - eps_aoccp[i] - eps_aoccp[j]);
                        Tp[a_local * naocc + i][b_local * naocc + j] = denom * (2.0 * iajb - ibja);
                        Tp[a_local * naocc + j][b_local * naocc + i] = denom * (2.0 * ibja - iajb);
                        Ip[a_local * naocc + i][b_local * naocc + j] = denom * (iajb);
                        Ip[a_local * naocc + j][b_local * naocc + i] = denom * (ibja);

                        e_ss += (iajb * iajb - iajb * ibja) * denom;
                        e_os += (iajb * iajb) * denom;

                        if (i != j) {
                            e_ss += (ibja * ibja - ibja * iajb) * denom;
                            e_os += (ibja * ibja) * denom;
                        }
                    }
                }
            }
            timer_off("DFMP2 T2");

            // Sort the gimp column blocks, if gimp occurred. The idea is to get a contiguous iajb tensor
            if (nb != max_a) {
                size_t counter = 0L;
                for (long int ind = 0L; ind < na * (size_t)naocc; ind++) {
                    ::memmove((void*)&Tp[0][counter], (void*)Tp[ind], sizeof(double) * nb * (size_t)naocc);
                    ::memmove((void*)&Ip[0][counter], (void*)Ip[ind], sizeof(double) * nb * (size_t)naocc);
                    counter += nb * (size_t)naocc;
                }
            }

            // DEFINITION: P_ij := - 1/2 * t^ab_ik t^ab_jk
            // Eq. 7 of DiStasio summed over both spin cases. We use spin-adapted intermediates.
            // The *2 in DGEMM accounts for spin summation. The /2 in Eq. 7 is accounted for when defining T and I.
            // This quantity is more commonly known as the Occ/Occ pure correlation OPDM.
            timer_on("DFMP2 Pij");
            C_DGEMM('T', 'N', naocc, naocc, na * (size_t)nb * naocc, -2.0, Tp[0], naocc, Ip[0], naocc, 1.0, Pijp[0],
                    naocc);
            timer_off("DFMP2 Pij");
        }
    }

    psio_->write_entry(PSIF_DFMP2_AIA, "P_ij", (char*)Pijp[0], sizeof(double) * naocc * naocc);

    psio_->close(PSIF_DFMP2_AIA, 1);
}
void RDFMP2::form_gamma() {
    apply_gamma(PSIF_DFMP2_AIA, ribasis_->nbf(), Caocc_->colspi()[0] * (size_t)Cavir_->colspi()[0]);
}
void RDFMP2::form_G_transpose() {
    apply_G_transpose(PSIF_DFMP2_AIA, ribasis_->nbf(), Caocc_->colspi()[0] * (size_t)Cavir_->colspi()[0]);
}
void RDFMP2::form_AB_x_terms() {
    auto naux = ribasis_->nbf();

    auto V = std::make_shared<Matrix>("G_PQ", naux, naux);
    V->load(psio_, PSIF_DFMP2_AIA, Matrix::SaveType::SubBlocks);
    V->hermitivitize();
    V->scale(2);
    std::map<std::string, SharedMatrix> densities = {{"(A|B)^x", V}};

    auto results = mintshelper_->metric_grad(densities, "DF_BASIS_MP2");

    for (const auto& kv: results) {
        gradients_[kv.first] = kv.second;
    }
}
void RDFMP2::form_Amn_x_terms() {
    // => Sizing <= //

    int natom = basisset_->molecule()->natom();
    int nso = basisset_->nbf();
    int naocc = Caocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];
    int nia = Caocc_->colspi()[0] * Cavir_->colspi()[0];
    int naux = ribasis_->nbf();

    // => Thread Count <= //

    int num_threads = 1;
#ifdef _OPENMP
    num_threads = Process::environment.get_n_threads();
#endif

    // => Integrals <= //

    IntegralFactory rifactory(ribasis_, BasisSet::zero_ao_basis_set(), basisset_, basisset_);
    std::vector<std::shared_ptr<TwoBodyAOInt> > eri;
    for (int t = 0; t < num_threads; t++) {
        eri.push_back(std::shared_ptr<TwoBodyAOInt>(rifactory.eri(1)));
    }

    // => ERI Sieve <= //
    const auto& shell_pairs = eri[0]->shell_pairs();
    int npairs = shell_pairs.size();

    // => Gradient Contribution <= //

    gradients_["(A|mn)^x"] = std::make_shared<Matrix>("(A|mn)^x Gradient", natom, 3);

    // => Memory Constraints <= //

    size_t memory = ((size_t)(options_.get_double("DFMP2_MEM_FACTOR") * memory_ / 8L));
    int max_rows;
    int maxP = ribasis_->max_function_per_shell();
    size_t row_cost = 0L;
    row_cost += nso * (size_t)nso;
    row_cost += nso * (size_t)naocc;
    row_cost += naocc * (size_t)navir;
    size_t rows = memory / row_cost;
    rows = (rows > naux ? naux : rows);
    rows = (rows < maxP ? maxP : rows);
    max_rows = (int)rows;

    // => Block Sizing <= //

    std::vector<int> Pstarts;
    int counter = 0;
    Pstarts.push_back(0);
    for (int P = 0; P < ribasis_->nshell(); P++) {
        int nP = ribasis_->shell(P).nfunction();
        if (counter + nP > max_rows) {
            counter = 0;
            Pstarts.push_back(P);
        }
        counter += nP;
    }
    Pstarts.push_back(ribasis_->nshell());
    // block_status(Pstarts, __FILE__,__LINE__);

    // => Temporary Buffers <= //

    auto Gia = std::make_shared<Matrix>("Gia", max_rows, naocc * navir);
    auto Gmi = std::make_shared<Matrix>("Gmi", max_rows, nso * naocc);
    auto Gmn = std::make_shared<Matrix>("Gmn", max_rows, nso * (size_t)nso);

    double** Giap = Gia->pointer();
    double** Gmip = Gmi->pointer();
    double** Gmnp = Gmn->pointer();

    double** Caoccp = Caocc_->pointer();
    double** Cavirp = Cavir_->pointer();

    // => Temporary Gradients <= //

    std::vector<SharedMatrix> Ktemps;
    for (int t = 0; t < num_threads; t++) {
        Ktemps.push_back(std::make_shared<Matrix>("Ktemp", natom, 3));
    }

    // => PSIO <= //

    psio_->open(PSIF_DFMP2_AIA, PSIO_OPEN_OLD);
    psio_address next_AIA = PSIO_ZERO;

    // => Master Loop <= //

    for (int block = 0; block < Pstarts.size() - 1; block++) {
        // > Sizing < //

        int Pstart = Pstarts[block];
        int Pstop = Pstarts[block + 1];
        int NP = Pstop - Pstart;

        int pstart = ribasis_->shell(Pstart).function_index();
        int pstop = (Pstop == ribasis_->nshell() ? naux : ribasis_->shell(Pstop).function_index());
        int np = pstop - pstart;

        // > G_ia^P -> G_mn^P < //

        psio_->read(PSIF_DFMP2_AIA, "G(Q|ia)", (char*)Giap[0], sizeof(double) * np * nia, next_AIA, &next_AIA);

#pragma omp parallel for num_threads(num_threads)
        for (int p = 0; p < np; p++) {
            C_DGEMM('N', 'T', nso, naocc, navir, 1.0, Cavirp[0], navir, Giap[p], navir, 0.0, Gmip[p], naocc);
        }

        C_DGEMM('N', 'T', np * (size_t)nso, nso, naocc, 1.0, Gmip[0], naocc, Caoccp[0], naocc, 0.0, Gmnp[0], nso);

        // On Prefactors:
        // One factor of 2 is built into the definition of the term.
        // Combined, the permutational factor and 0.5 * (G(P|mn) + G(P|nm)) account for us summing over ordered shell pairs. 
        // Spin cases are accounted for because G(Q|ia) is spin-summed

// > Integrals < //
#pragma omp parallel for schedule(dynamic) num_threads(num_threads)
        for (long int PMN = 0L; PMN < static_cast<long int>(NP) * npairs; PMN++) {
            int thread = 0;
#ifdef _OPENMP
            thread = omp_get_thread_num();
#endif

            int P = PMN / npairs + Pstart;
            int MN = PMN % npairs;
            int M = shell_pairs[MN].first;
            int N = shell_pairs[MN].second;

            eri[thread]->compute_shell_deriv1(P, 0, M, N);

            const auto buffer = eri[thread]->buffer();
            const auto &buffers = eri[thread]->buffers();

            int nP = ribasis_->shell(P).nfunction();
            int cP = ribasis_->shell(P).ncartesian();
            int aP = ribasis_->shell(P).ncenter();
            int oP = ribasis_->shell(P).function_index() - pstart;

            int nM = basisset_->shell(M).nfunction();
            int cM = basisset_->shell(M).ncartesian();
            int aM = basisset_->shell(M).ncenter();
            int oM = basisset_->shell(M).function_index();

            int nN = basisset_->shell(N).nfunction();
            int cN = basisset_->shell(N).ncartesian();
            int aN = basisset_->shell(N).ncenter();
            int oN = basisset_->shell(N).function_index();

            const double* Px = buffers[0];
            const double* Py = buffers[1];
            const double* Pz = buffers[2];
            const double* Mx = buffers[3];
            const double* My = buffers[4];
            const double* Mz = buffers[5];
            const double* Nx = buffers[6];
            const double* Ny = buffers[7];
            const double* Nz = buffers[8];

            double perm = (M == N ? 1.0 : 2.0);

            double** grad_Kp = Ktemps[thread]->pointer();

            for (int p = 0; p < nP; p++) {
                for (int m = 0; m < nM; m++) {
                    for (int n = 0; n < nN; n++) {
                        double Jval =
                            2.0 * perm *
                            (0.5 * (Gmnp[p + oP][(m + oM) * nso + (n + oN)] + Gmnp[p + oP][(n + oN) * nso + (m + oM)]));
                        grad_Kp[aP][0] += Jval * (*Px);
                        grad_Kp[aP][1] += Jval * (*Py);
                        grad_Kp[aP][2] += Jval * (*Pz);
                        grad_Kp[aM][0] += Jval * (*Mx);
                        grad_Kp[aM][1] += Jval * (*My);
                        grad_Kp[aM][2] += Jval * (*Mz);
                        grad_Kp[aN][0] += Jval * (*Nx);
                        grad_Kp[aN][1] += Jval * (*Ny);
                        grad_Kp[aN][2] += Jval * (*Nz);

                        Px++;
                        Py++;
                        Pz++;
                        Mx++;
                        My++;
                        Mz++;
                        Nx++;
                        Ny++;
                        Nz++;
                    }
                }
            }
        }
    }

    // => Temporary Gradient Reduction <= //

    for (int t = 0; t < num_threads; t++) {
        gradients_["(A|mn)^x"]->add(Ktemps[t]);
    }

    psio_->close(PSIF_DFMP2_AIA, 1);
}
void RDFMP2::form_L() {
    // => Sizing <= //

    int nso = basisset_->nbf();
    int naocc = Caocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];
    int nia = Caocc_->colspi()[0] * Cavir_->colspi()[0];
    int naux = ribasis_->nbf();

    // => Thread Count <= //

    int num_threads = 1;
#ifdef _OPENMP
    num_threads = Process::environment.get_n_threads();
#endif

    // => Integrals <= //

    IntegralFactory rifactory(ribasis_, BasisSet::zero_ao_basis_set(), basisset_, basisset_);
    std::vector<std::shared_ptr<TwoBodyAOInt> > eri;
    for (int t = 0; t < num_threads; t++) {
        eri.push_back(std::shared_ptr<TwoBodyAOInt>(rifactory.eri()));
    }

    // => ERI Sieve <= //

    const auto& shell_pairs = eri[0]->shell_pairs();
    int npairs = shell_pairs.size();

    // => Memory Constraints <= //

    size_t memory = static_cast<size_t>((options_.get_double("DFMP2_MEM_FACTOR") * memory_ / 8L));
    memory -= static_cast<size_t>(naocc) * static_cast<size_t>(nso);
    memory -= static_cast<size_t>(navir) * static_cast<size_t>(nso);
    memory -= static_cast<size_t>(naocc) * static_cast<size_t>(navir);
    int max_rows;
    int maxP = ribasis_->max_function_per_shell();
    size_t row_cost = 0L;
    row_cost += static_cast<size_t>(nso)   * static_cast<size_t>(nso);
    row_cost += static_cast<size_t>(nso)   * static_cast<size_t>(naocc);
    row_cost += static_cast<size_t>(nso)   * static_cast<size_t>(navir);
    row_cost += static_cast<size_t>(naocc) * static_cast<size_t>(navir);
    size_t rows = memory / row_cost;
    rows = (rows > naux ? naux : rows);
    rows = (rows < maxP ? maxP : rows);
    max_rows = static_cast<int>(rows);

    // => Block Sizing <= //

    std::vector<int> Pstarts;
    int counter = 0;
    Pstarts.push_back(0);
    for (int P = 0; P < ribasis_->nshell(); P++) {
        int nP = ribasis_->shell(P).nfunction();
        if (counter + nP > max_rows) {
            counter = 0;
            Pstarts.push_back(P);
        }
        counter += nP;
    }
    Pstarts.push_back(ribasis_->nshell());
    // block_status(Pstarts, __FILE__,__LINE__);

    // => Temporary Buffers <= //

    auto Gia = std::make_shared<Matrix>("Gia", max_rows, naocc * navir);
    auto Gim = std::make_shared<Matrix>("Pim", max_rows, nso * naocc);
    auto Gam = std::make_shared<Matrix>("Pam", max_rows, nso * navir);
    auto Gmn = std::make_shared<Matrix>("Pmn", max_rows, nso * (size_t)nso);

    auto Giap = Gia->pointer();
    auto Gimp = Gim->pointer();
    auto Gamp = Gam->pointer();
    auto Gmnp = Gmn->pointer();

    auto Caoccp = Caocc_->pointer();
    auto Cavirp = Cavir_->pointer();

    std::vector<double> temp(naocc * navir);

    // => Targets <= //

    auto Lmi = std::make_shared<Matrix>("L_ma", nso, naocc);
    auto Lma = std::make_shared<Matrix>("L_mi", nso, navir);
    auto Lmip = Lmi->pointer();
    auto Lmap = Lma->pointer();

    // => PSIO <= //

    psio_->open(PSIF_DFMP2_AIA, PSIO_OPEN_OLD);
    psio_address next_AIA = PSIO_ZERO;

    // => Master Loop <= //

    for (int block = 0; block < Pstarts.size() - 1; block++) {
        // > Sizing < //

        int Pstart = Pstarts[block];
        int Pstop = Pstarts[block + 1];
        int NP = Pstop - Pstart;

        int pstart = ribasis_->shell(Pstart).function_index();
        int pstop = (Pstop == ribasis_->nshell() ? naux : ribasis_->shell(Pstop).function_index());
        int np = pstop - pstart;

        // > G_ia^P Read < //

        psio_->read(PSIF_DFMP2_AIA, "G(Q|ia)", (char*)Giap[0], sizeof(double) * np * nia, next_AIA, &next_AIA);

        // > Integrals < //
        Gmn->zero();
#pragma omp parallel for schedule(dynamic) num_threads(num_threads)
        for (long int PMN = 0L; PMN < static_cast<long int>(NP) * npairs; PMN++) {
            int thread = 0;
#ifdef _OPENMP
            thread = omp_get_thread_num();
#endif

            int P = PMN / npairs + Pstart;
            int MN = PMN % npairs;
            int M = shell_pairs[MN].first;
            int N = shell_pairs[MN].second;

            eri[thread]->compute_shell(P, 0, M, N);

            const double* buffer = eri[thread]->buffer();

            int nP = ribasis_->shell(P).nfunction();
            int oP = ribasis_->shell(P).function_index() - pstart;

            int nM = basisset_->shell(M).nfunction();
            int oM = basisset_->shell(M).function_index();

            int nN = basisset_->shell(N).nfunction();
            int oN = basisset_->shell(N).function_index();

            for (int p = 0; p < nP; p++) {
                for (int m = 0; m < nM; m++) {
                    for (int n = 0; n < nN; n++) {
                        Gmnp[p + oP][(m + oM) * nso + (n + oN)] = Gmnp[p + oP][(n + oN) * nso + (m + oM)] = (*buffer++);
                    }
                }
            }
        }

        // DEFINITION: L_ma := B(mi|Q)G(Q|ia)
        // Eq. 20, 29 of DiStasio
        // Used to construct Z-vector terms
        // This is spin-summed because G(Q|ia) is
        // N.B. Compared to DiStasio, this equation has an extra factor of -1. Adjust equations using this intermediate accordingly.

#pragma omp parallel for
        for (int p = 0; p < np; p++) {
            C_DGEMM('T', 'N', naocc, nso, nso, 1.0, Caoccp[0], naocc, Gmnp[p], nso, 0.0, Gimp[p], nso);
        }

        C_DGEMM('T', 'N', nso, navir, naocc * (size_t)np, 1.0, Gimp[0], nso, Giap[0], navir, 1.0, Lmap[0], navir);

        // Sort G_P^ia to G_P^ai
        for (int p = 0; p < np; p++) {
            ::memcpy((void*)temp.data(), (void*)Giap[p], sizeof(double) * naocc * navir);
            for (int i = 0; i < naocc; i++) {
                C_DCOPY(navir, &temp[i * navir], 1, &Giap[p][i], naocc);
            }
        }

        // DEFINITION: L_mi := B(ma|Q)G(Q|ia)
        // Eq. 19, 28 of DiStasio
        // Used to construct Z-vector terms
        // This is spin-summed because G(Q|ia) is

#pragma omp parallel for
        for (int p = 0; p < np; p++) {
            C_DGEMM('T', 'N', navir, nso, nso, 1.0, Cavirp[0], navir, Gmnp[p], nso, 0.0, Gamp[p], nso);
        }

        C_DGEMM('T', 'N', nso, naocc, navir * (size_t)np, 1.0, Gamp[0], nso, Giap[0], naocc, 1.0, Lmip[0], naocc);
    }

    psio_->write_entry(PSIF_DFMP2_AIA, "L_mi", (char*)Lmip[0], sizeof(double) * nso * naocc);
    psio_->write_entry(PSIF_DFMP2_AIA, "L_ma", (char*)Lmap[0], sizeof(double) * nso * navir);

    psio_->close(PSIF_DFMP2_AIA, 1);
}
void RDFMP2::form_P() {
    // => Sizing <= //

    int nso = basisset_->nbf();
    int nfocc = Cfocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];
    int naocc = Caocc_->colspi()[0];
    int nfvir = Cfvir_->colspi()[0];
    int nmo = nfocc + naocc + navir + nfvir;

    // => Tensors <= //

    auto Pij = std::make_shared<Matrix>("Pij", naocc, naocc);
    auto Pab = std::make_shared<Matrix>("Pab", navir, navir);
    auto PIj = std::make_shared<Matrix>("PIj", nfocc, naocc);
    auto PAb = std::make_shared<Matrix>("PAb", nfvir, navir);
    auto Ppq = std::make_shared<Matrix>("Ppq", nmo, nmo);

    auto Pijp = Pij->pointer();
    auto Pabp = Pab->pointer();
    auto PIjp = PIj->pointer();
    auto PAbp = PAb->pointer();
    auto Ppqp = Ppq->pointer();

    auto Lmi = std::make_shared<Matrix>("L_mi", nso, naocc);
    auto Lma = std::make_shared<Matrix>("L_ma", nso, navir);

    double** Lmip = Lmi->pointer();
    double** Lmap = Lma->pointer();

    // => Read-in <= //

    psio_->open(PSIF_DFMP2_AIA, 1);
    psio_->read_entry(PSIF_DFMP2_AIA, "P_ij", (char*)Pijp[0], sizeof(double) * naocc * naocc);
    psio_->read_entry(PSIF_DFMP2_AIA, "P_ab", (char*)Pabp[0], sizeof(double) * navir * navir);
    psio_->read_entry(PSIF_DFMP2_AIA, "L_mi", (char*)Lmip[0], sizeof(double) * nso * naocc);
    psio_->read_entry(PSIF_DFMP2_AIA, "L_ma", (char*)Lmap[0], sizeof(double) * nso * navir);

    // => Occ-Occ <= //

    for (int i = 0; i < naocc; i++) {
        ::memcpy((void*)&Ppqp[nfocc + i][nfocc], (void*)Pijp[i], sizeof(double) * naocc);
    }

    // => Virt-Virt <= //

    for (int a = 0; a < navir; a++) {
        ::memcpy((void*)&Ppqp[nfocc + naocc + a][nfocc + naocc], (void*)Pabp[a], sizeof(double) * navir);
    }

    // => Frozen-Core/Occ <= //

    if (nfocc) {
        // P_iJ := C_mJ L_mi / (ei - eJ)
        // This is spin-summed because L_mi is
        // This is a block of the OPDM that is added directly to the entire OPDM
        double** Cfoccp = Cfocc_->pointer();
        double* eps_foccp = eps_focc_->pointer();
        double* eps_aoccp = eps_aocc_->pointer();

        C_DGEMM('T', 'N', nfocc, naocc, nso, 1.0, Cfoccp[0], nfocc, Lmip[0], naocc, 0.0, PIjp[0], naocc);
        for (int i = 0; i < naocc; i++) {
            for (int J = 0; J < nfocc; J++) {
                PIjp[J][i] /= (eps_aoccp[i] - eps_foccp[J]);
            }
        }

        for (int J = 0; J < nfocc; J++) {
            C_DCOPY(naocc, PIjp[J], 1, &Ppqp[J][nfocc], 1);
            C_DCOPY(naocc, PIjp[J], 1, &Ppqp[nfocc][J], nmo);
        }
    }

    // => Frozen-Virt/Virt <= //

    if (nfvir) {
        // P_Ab := C_mA L_mb / (eb - eA)
        // This is spin-summed because L_mb is
        // This is a block of the OPDM that is added directly to the entire OPDM
        double** Cfvirp = Cfvir_->pointer();
        double* eps_fvirp = eps_fvir_->pointer();
        double* eps_avirp = eps_avir_->pointer();

        C_DGEMM('T', 'N', nfvir, navir, nso, 1.0, Cfvirp[0], nfvir, Lmap[0], navir, 0.0, PAbp[0], navir);
        for (int b = 0; b < navir; b++) {
            for (int A = 0; A < nfvir; A++) {
                PAbp[A][b] /= (eps_avirp[b] - eps_fvirp[A]);
            }
        }

        for (int B = 0; B < nfvir; B++) {
            C_DCOPY(navir, PAbp[B], 1, &Ppqp[nfocc + naocc + navir + B][nfocc + naocc], 1);
            C_DCOPY(navir, PAbp[B], 1, &Ppqp[nfocc + naocc][nfocc + naocc + navir + B], nmo);
        }
    }

    // DEFINITION: P_pq
    // This is the spin-summed density matrix, eq 6-10 of DiStasio, plus (later) the reference density.
    // N.B. This matrix is incomplete! The occupied/virtual block, eq. 10, cannot be added until we solve for the Z-vector.
    // Other formulations, differ in how they assign terms to the OPDM vs the Z-vector. The distinction isn't well-defined.
    // Further, we will add the reference to this.
    psio_->write_entry(PSIF_DFMP2_AIA, "P_pq", (char*)Ppqp[0], sizeof(double) * nmo * nmo);
    psio_->close(PSIF_DFMP2_AIA, 1);
}
void RDFMP2::form_W() {
    // => Sizing <= //

    int nso = basisset_->nbf();
    int nfocc = Cfocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];
    int naocc = Caocc_->colspi()[0];
    int nfvir = Cfvir_->colspi()[0];
    int nmo = nfocc + naocc + navir + nfvir;

    // => Tensors <= //

    auto Wpq1 = std::make_shared<Matrix>("Wpq1", nmo, nmo);
    auto Wpq1p = Wpq1->pointer();

    auto Ppq = std::make_shared<Matrix>("Ppq", nmo, nmo);
    auto Ppqp = Ppq->pointer();

    auto Lmi = std::make_shared<Matrix>("L_mi", nso, naocc);
    auto Lma = std::make_shared<Matrix>("L_ma", nso, navir);
    auto Lia = std::make_shared<Matrix>("L_ia", naocc + nfocc, navir + nfvir);

    auto Lmip = Lmi->pointer();
    auto Lmap = Lma->pointer();
    auto Liap = Lia->pointer();

    auto Cfoccp = Cfocc_->pointer();
    auto Caoccp = Caocc_->pointer();
    auto Cavirp = Cavir_->pointer();
    auto Cfvirp = Cfvir_->pointer();

    // => Read-in <= //

    psio_->open(PSIF_DFMP2_AIA, 1);
    psio_->read_entry(PSIF_DFMP2_AIA, "P_pq", (char*)Ppqp[0], sizeof(double) * nmo * nmo);
    psio_->read_entry(PSIF_DFMP2_AIA, "L_mi", (char*)Lmip[0], sizeof(double) * nso * naocc);
    psio_->read_entry(PSIF_DFMP2_AIA, "L_ma", (char*)Lmap[0], sizeof(double) * nso * navir);

    // => Term 1 <= //
    // All formulas for Term 1 are given in the block of five unnumbered equations on pg. 842
    // Note that the Lagrangians are spin-summed, so the final equations are as well.

    // We divide by 1/2 now and correct for it later. 
    // In some cases, we correct when we hermtivitize.
    // In other cases, we correct with a "subtle trick" later in the code. (Search those words to see where.)
    // In yet other cases, the DiStasio paper is just wrong, and no correction is needed.

    // => Occ/Occ <= //
    // W_ij := -1/2 * C_mi L_mj (DiStasio 11); Corrected when we hermitvitize.
    C_DGEMM('T', 'N', naocc, naocc, nso, -0.5, Caoccp[0], naocc, Lmip[0], naocc, 0.0, &Wpq1p[nfocc][nfocc], nmo);
    // => Frozen-Core/Occ <= //
    if (nfocc) {
        // W_Ij := -1/2 * C_mI L_mj (DiStasio 11)
        // No correction needed. Equation 11 needs an extra factor of 1/2.
        // You can compare DiStasio's formula to Evangelista's (correct) formula to see this yourself.
        C_DGEMM('T', 'N', nfocc, naocc, nso, -0.5, Cfoccp[0], nfocc, Lmip[0], naocc, 0.0, &Wpq1p[0][nfocc], nmo);
    }

    // => Virt/Virt <= //
    // W_ab := -1/2 * C_ma L_mb (DiStasio 12); Corrected when we hermitivitize
    C_DGEMM('T', 'N', navir, navir, nso, -0.5, Cavirp[0], navir, Lmap[0], navir, 0.0,
            &Wpq1p[nfocc + naocc][nfocc + naocc], nmo);
    // => Frozen-Virt/Virt <= //
    if (nfvir) {
        // W_Ab := -1/2 * C_mA L_mb (DiStasio 12)
        // No correction needed. Equation 12 needs an extra factor of 1/2.
        // You can compare DiStasio's formula to Evangelista's (correct) formula to see this yourself.
        C_DGEMM('T', 'N', nfvir, navir, nso, -0.5, Cfvirp[0], nfvir, Lmap[0], navir, 0.0,
                &Wpq1p[nfocc + naocc + navir][nfocc + naocc], nmo);
    }


    // > Occ-Virt <= //
    // WARNING! DiStasio 13 is in error. The last expression should be W_ia, and j must in occ.
    // W_ia := -1/2 C_mi L_ma (DiStasio 13); Corrected with the trick.
    C_DGEMM('T', 'N', naocc, navir, nso, -0.5, Caoccp[0], naocc, Lmap[0], navir, 0.0, &Wpq1p[nfocc][nfocc + naocc],
            nmo);
    if (nfocc) {
        // W_Ia := -1/2 C_mI L_ma (DiStasio 13); Corrected with the trick
        C_DGEMM('T', 'N', nfocc, navir, nso, -0.5, Cfoccp[0], nfocc, Lmap[0], navir, 0.0, &Wpq1p[0][nfocc + naocc],
                nmo);
    }

    // > Vir-Occ < //
    // These terms don't actually belong in the W terms, but we need them in the L terms.
    // We'll keep it here for now and get rid of it later with the trick.
    C_DGEMM('T', 'N', navir, naocc, nso, -0.5, Cavirp[0], navir, Lmip[0], naocc, 0.0, &Wpq1p[nfocc + naocc][nfocc],
            nmo);
    if (nfvir) {
        C_DGEMM('T', 'N', nfvir, naocc, nso, -0.5, Cfvirp[0], nfvir, Lmip[0], naocc, 0.0,
                &Wpq1p[nfocc + naocc + navir][nfocc], nmo);
    }

    // => Lia (L contributions) <= //
    // First two terms of DiStasio 18... With some modfications

    // Multiply by 2 to remove factor of 0.5 applied above
    for (int i = 0; i < (nfocc + naocc); i++) {
        for (int a = 0; a < (nfvir + navir); a++) {
            Liap[i][a] = 2.0 * (Wpq1p[i][a + naocc + nfocc] - Wpq1p[a + naocc + nfocc][i]);
        }
    }

    // W_pq = W_pq + W_qp
    Wpq1->hermitivitize();
    Wpq1->scale(2.0);

    // => Write-out <= //

    psio_->write_entry(PSIF_DFMP2_AIA, "L_ia", (char*)Liap[0], sizeof(double) * (naocc + nfocc) * (navir + nfvir));
    psio_->write_entry(PSIF_DFMP2_AIA, "W", (char*)Wpq1p[0], sizeof(double) * nmo * nmo);
    psio_->close(PSIF_DFMP2_AIA, 1);
}
void RDFMP2::form_Z() {
    // => Sizing <= //

    int nso = basisset_->nbf();
    int nfocc = Cfocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];
    int naocc = Caocc_->colspi()[0];
    int nfvir = Cfvir_->colspi()[0];
    int nmo = nfocc + naocc + navir + nfvir;
    int nocc = nfocc + naocc;
    int nvir = nfvir + navir;

    // => Tensors <= //

    auto Wpq1 = std::make_shared<Matrix>("Wpq1", nmo, nmo);
    auto Wpq1p = Wpq1->pointer();
    auto Wpq2 = std::make_shared<Matrix>("Wpq2", nmo, nmo);
    auto Wpq2p = Wpq2->pointer();
    auto Wpq3 = std::make_shared<Matrix>("Wpq3", nmo, nmo);
    auto Wpq3p = Wpq3->pointer();

    auto Ppq = std::make_shared<Matrix>("Ppq", nmo, nmo);
    auto Ppqp = Ppq->pointer();

    auto Lia = std::make_shared<Matrix>("L_ia", naocc + nfocc, navir + nfvir);
    auto Liap = Lia->pointer();

    auto Cocc = Ca_subset("AO", "OCC");
    auto Cvir = Ca_subset("AO", "VIR");
    auto C = Ca_subset("AO", "ALL");

    auto Cfoccp = Cfocc_->pointer();
    auto Caoccp = Caocc_->pointer();
    auto Cavirp = Cavir_->pointer();
    auto Cfvirp = Cfvir_->pointer();

    auto Coccp = Cocc->pointer();
    auto Cvirp = Cvir->pointer();
    auto Cp = C->pointer();

    auto eps_occ = epsilon_a_subset("AO", "OCC");
    auto eps_vir = epsilon_a_subset("AO", "VIR");
    auto eps = epsilon_a_subset("AO", "ALL");
    auto epsp = eps->pointer();

    // => CPHF/JK Object <= //

    auto cphf = std::make_shared<RCPHF>(reference_wavefunction_, options_);
    cphf->set_C(C);
    cphf->set_Caocc(Cocc);
    cphf->set_Cavir(Cvir);
    cphf->set_eps_aocc(eps_occ);
    cphf->set_eps_avir(eps_vir);
    cphf->preiterations();

    auto jk = cphf->jk();
    auto& Cl = jk->C_left();
    auto& Cr = jk->C_right();
    const auto& J = jk->J();
    const auto& K = jk->K();

    // => Read-in <= //

    psio_->open(PSIF_DFMP2_AIA, 1);
    psio_->read_entry(PSIF_DFMP2_AIA, "P_pq", (char*)Ppqp[0], sizeof(double) * nmo * nmo);

    auto T = std::make_shared<Matrix>("T", nocc, nso);
    auto Tp = T->pointer();
    auto dPpq = std::make_shared<Matrix>("dP", nmo, nmo);
    auto dPpqp = dPpq->pointer();
    auto AP = std::make_shared<Matrix>("A_mn^ls P_ls^(2)", nso, nso);
    auto APp = AP->pointer();
    SharedMatrix Dtemp;

    if (options_.get_bool("OPDM_RELAX")) {
        psio_->read_entry(PSIF_DFMP2_AIA, "W", (char*)Wpq1p[0], sizeof(double) * nmo * nmo);
        psio_->read_entry(PSIF_DFMP2_AIA, "L_ia", (char*)Liap[0], sizeof(double) * (naocc + nfocc) * (navir + nfvir));

        // => Lia += 1/2 A_pqia P_pq (unrelaxed) <= //

        // We're using a Cholesky decomposition so we can use JK. See README.
        // > Factor the unrelaxed P^(2) (hopefully low rank) < //
        std::pair<SharedMatrix, SharedMatrix> factor1 =
            Ppq->partial_square_root(options_.get_double("DFMP2_P2_TOLERANCE"));
        auto P1 = factor1.first;
        auto N1 = factor1.second;

        // > Back-transform the transition orbitals < //
        auto P1AO = linalg::doublet(C, P1);
        auto N1AO = linalg::doublet(C, N1);

        // > Form the J/K-like matrices (P,N contributions are separable) < //
        Cl.clear();
        Cr.clear();
        Cl.push_back(P1AO);
        Cl.push_back(N1AO);

        jk->compute();

        SharedMatrix J1 = J[0];
        SharedMatrix K1 = K[0];
        J1->subtract(J[1]);
        K1->subtract(K[1]);
        auto J1p = J1->pointer();
        auto K1p = K1->pointer();

        J1->scale(2.0);
        K1->scale(1.0);
        AP->add(J1);
        AP->subtract(K1);

        // > Form the contribution to Lia from the J/K-like matrices < //

        // L_ia += -1.0 (spin) C_mi { [ 4(mn|pq) - (mq|pn) - (mq|nq)] P_pq } C_na
        C_DGEMM('T', 'N', nocc, nso, nso, 1.0, Coccp[0], nocc, APp[0], nso, 0.0, Tp[0], nso);
        C_DGEMM('N', 'N', nocc, nvir, nso, 1.0, Tp[0], nso, Cvirp[0], nvir, 1.0, Liap[0], nvir);

        // Lia->print();

        // => (\delta_ij \delta_ab (\epsilon_a - \epsilon_i) + A_ia,jb) Z_jb = L_ia <= //

        auto& b = cphf->b();
        auto& x = cphf->x();

        // The occ/vir (frozen or not) blocks of the density are given by b.
        // See Aikens eq. 67
        b["L_ia"] = Lia;
        cphf->compute_energy();
        auto Zia = x["L_ia"];
        Zia->scale(-1.0);

        // > Add Pia and Pai into the OPDM < //
        auto Ziap = Zia->pointer();
        for (int i = 0; i < nocc; i++) {
            for (int a = 0; a < nvir; a++) {
                dPpqp[i][a + nocc] = dPpqp[a + nocc][i] = Ziap[i][a];
            }
        }

        // UPDATE: P_pq: This quantity is now the relaxed density matrix. The occupied-virtual block is nonzero.
        Ppq->add(dPpq);

        Dtemp = Ppq->clone();

        // Scale the OPDM so it's no longer spin-summed.
        Dtemp->scale(0.5);

        // Add in the reference density
        for (int i = 0; i < nocc; ++i) Dtemp->add(i, i, 1.0);
        Ca_ = std::make_shared<Matrix>("DF-MP2 Natural Orbitals", nsopi_, nmopi_);
        epsilon_a_ = std::make_shared<Vector>("DF-MP2 NO Occupations", nmopi_);
        Da_ = std::make_shared<Matrix>("DF-MP2 relaxed density", nsopi_, nsopi_);

    } else {
        // Don't relax the OPDM
        Dtemp = Ppq->clone();

        // Scale the OPDM so it's no longer spin-summed.
        Dtemp->scale(0.5);

        // Add in the reference density
        for (int i = 0; i < nocc; ++i) Dtemp->add(i, i, 1.0);
        Ca_ = std::make_shared<Matrix>("DF-MP2 (unrelaxed) Natural Orbitals", nsopi_, nmopi_);
        epsilon_a_ = std::make_shared<Vector>("DF-MP2 (unrelaxed) NO Occupations", nmopi_);
        Da_ = std::make_shared<Matrix>("DF-MP2 unrelaxed density", nsopi_, nsopi_);
    }

    compute_opdm_and_nos(Dtemp, Da_, Ca_, epsilon_a_);
    Cb_ = Ca_;
    epsilon_b_ = epsilon_a_;
    Db_ = Da_;

    if (options_.get_bool("ONEPDM")) {
        // Shut everything down; only the OPDM was requested
        psio_->write_entry(PSIF_DFMP2_AIA, "P_pq", (char*)Ppqp[0], sizeof(double) * nmo * nmo);
        psio_->close(PSIF_DFMP2_AIA, 1);
        cphf->postiterations();

        return;
    }

    // => Wik -= 1/2 A_pqik P_pq (relaxed) <= //

    // We're using a Cholesky decomposition so we can use JK. See README.
    // > Factor the relaxation contribution dP^(2) (hopefully low rank) < //
    std::pair<SharedMatrix, SharedMatrix> factor2 =
        dPpq->partial_square_root(options_.get_double("DFMP2_P2_TOLERANCE"));
    auto P2 = factor2.first;
    auto N2 = factor2.second;

    // > Back-transform the transition orbitals < //
    auto P2AO = linalg::doublet(C, P2);
    auto N2AO = linalg::doublet(C, N2);

    // > Form the J/K-like matrices (P,N contributions are separable) < //
    Cl.clear();
    Cr.clear();
    Cl.push_back(P2AO);
    Cl.push_back(N2AO);

    jk->compute();

    auto J2 = J[0];
    auto K2 = K[0];
    J2->subtract(J[1]);
    K2->subtract(K[1]);
    auto J2p = J2->pointer();
    auto K2p = K2->pointer();

    J2->scale(2.0);
    K2->scale(1.0);
    AP->add(J2);
    AP->subtract(K2);

    // > Form the contribution to Lia from the J/K-like matrices < //
    // Form the spin-summed version of Distasio 17. It takes a spin-summed density and
    // returns a spin-summed W matrix.
    // Two important notes:
    // 1. Because P is symmetric, (mq|pn) P_pq = (mp|nq) P_pq, so we combine the last two terms.
    // 2. We absorb the 1/2 into the sum of integral, so 4J - 2K => 2J - K.

    // W_ik -= 1/2 (spin) C_mi { [ 4(mn|pq) - (mq|pn) - (mp|nq)] P_pq } C_nk
    C_DGEMM('T', 'N', nocc, nso, nso, 1.0, Coccp[0], nocc, APp[0], nso, 0.0, Tp[0], nso);

    // occ-occ term
    C_DGEMM('N', 'N', nocc, nocc, nso, -1.0, Tp[0], nso, Coccp[0], nocc, 0.0, &Wpq3p[0][0], nmo);

    // This next term is an extremely subtle trick. It's helpful to compare Wang to DiStasio.
    // All orbital energies correct the orbital energy term below. All other terms correct for
    // something back in form_W.
    // WANG TO DISTASIO CONVERSIONS
    // w^ij_ab => t^ij_ab
    // w^ab_ij => - t^ij_ab
    // z^P_Q => 2 P_PQ
    // v^pq_rs => g^pq_rs (Antisymmetrized integral, always valid)
    // v^qr_ps => 1/2 A_pq,rs (when contracted against a density; special case of above)
    // EXPLANATION OF THE CASES
    // Case 1: I frozen, A frozen
    // z^I_A (e_I - e_A) = v_qI,pA z_pq
    // 2 P^I_A (eI - eA) = A_pq,IA P_pq
    // P^I_A (eI - eA) = 1/2 A_pq,IA P_pq
    // We have 1/2 A_pq,IA P_pq, so end with -1/2 P^I_A(eI-eA).
    // Case 2: I frozen, A active
    // z^I_a (e_I - e_a) + v^Ib_ij t^ij_ab = v^qI_pa z_pq
    // 2 P^I_a (e_I - e_a) + g^Ib_ij t^ij_ab = A_pq,Ia P_pq
    // P^I_a (e_I - e_a) + 1/2 g^Ib_ij t^ij_ab = 1/2 A_pq,Ia P_pq
    // We have 1/2 A_pq,Ia P_pq, so end with -1/2 P^I_a (e_I - e_a) - 1/4 g^Ib_ij t^ij_ab.
    // Case 3: i active, A active
    // z^i_a (e_i - e_a) + v^ib_kl t^kl_ab - v^cd_aj t^ij_cd = v^qi_pa z^p_q
    // 2P^i_a (e_i - e_a) + g^ib_kl t^kl_ab - g^cd_aj t^ij_cd = A_pq,ia P_pq
    // P^i_a (e_i - e_a) + 1/2 g^ib_kl t^kl_ab - 1/2 g^cd_aj t^ij_cd = 1/2 A_pq,ia P_pq
    // We have 1/2 A_pq,ia P_pq, so end with -1/2 P^i_a (e_i - e_a) -1/4 g^ib_kl t^kl_ab + 1/4 g^cd_aj t^ij_cd
    // Case 4: i active, A frozen
    // z^i_A (e_i - e_a) - t^ij_ab v^ab_Aj = v^qi_pA z_pq
    // 2 P^i_A (e_i - e_a) - t^ij_ab g^ab_Aj = A_pq,iA P_pq
    // P^i_A (e_i - e_a) - 1/2 t^ij_ab g^ab_Aj = 1/2 A_pq,iA P_pq
    // We have 1/2 A_pq,iA P_pq, so end with -1/2 P^i_A (e_i - e_a) + 1/4 t^ij_ab g^ab_Aj
    C_DGEMM('N', 'N', nocc, nvir, nso, -0.5, Tp[0], nso, Cvirp[0], nvir, 0.0, &Wpq3p[0][nocc], nmo);
    C_DGEMM('T', 'T', nvir, nocc, nso, -0.5, Cvirp[0], nvir, Tp[0], nso, 0.0, &Wpq3p[nocc][0], nmo);

    // => W Term 2 <= //
    // Equations 14-16 of DiStasio
    // Although the summation range includes some terms that don't appear in Term 2, they all have zero Ppq.
    // The bigger concern is that for the occupied-virtual block, the correct formula should have a prefactor
    // of -1 and exclude the virtual orbital. This is corrected in the above terms.
    // P_pq is spin-summed, handling spin-integration for us.

    for (int p = 0; p < nmo; p++) {
        for (int q = 0; q < nmo; q++) {
            Wpq2p[p][q] = -0.5 * (epsp[p] + epsp[q]) * Ppqp[p][q];
        }
    }

    // => Final W <= //

    Wpq1->add(Wpq2);
    Wpq1->add(Wpq3);
    Wpq1->set_name("Wpq");

    psio_->write_entry(PSIF_DFMP2_AIA, "W", (char*)Wpq1p[0], sizeof(double) * nmo * nmo);

    // => Final P <= //

    psio_->write_entry(PSIF_DFMP2_AIA, "P_pq", (char*)Ppqp[0], sizeof(double) * nmo * nmo);

    // => Finalize <= //

    psio_->close(PSIF_DFMP2_AIA, 1);
    cphf->postiterations();
}
void RDFMP2::form_gradient() {
    // => Sizing <= //

    int nso = basisset_->nbf();
    int nfocc = Cfocc_->colspi()[0];
    int naocc = Caocc_->colspi()[0];
    int navir = Cavir_->colspi()[0];
    int nfvir = Cfvir_->colspi()[0];
    int nmo = nfocc + naocc + navir + nfvir;
    int nocc = nfocc + naocc;

    // => Tensors <= //

    auto W = std::make_shared<Matrix>("W", nmo, nmo);
    auto Wp = W->pointer();

    auto P2 = std::make_shared<Matrix>("P_pq", nmo, nmo);
    auto P2p = P2->pointer();

    auto Cocc = reference_wavefunction_->Ca_subset("AO", "OCC");
    auto C = reference_wavefunction_->Ca_subset("AO", "ALL");

    auto Coccp = Cocc->pointer();
    auto Cp = C->pointer();

    auto eps = reference_wavefunction_->epsilon_a_subset("AO", "ALL");
    auto epsp = eps->pointer();

    // => Read-in <= //

    psio_->open(PSIF_DFMP2_AIA, 1);
    psio_->read_entry(PSIF_DFMP2_AIA, "P_pq", (char*)P2p[0], sizeof(double) * nmo * nmo);
    psio_->read_entry(PSIF_DFMP2_AIA, "W", (char*)Wp[0], sizeof(double) * nmo * nmo);

    // => Dress for SCF <= //

    SharedMatrix P2F(P2->clone());
    double** P2Fp = P2F->pointer();
    P2F->scale(2.0);

    // UPDATE: W : The HF EWDM is added in.
    // UPDATE: P_pq : The spin-summed RHF density matrix is added to P_pq.
    W->scale(-1.0);
    for (int i = 0; i < nocc; i++) {
        Wp[i][i] += 2.0 * epsp[i];
        P2p[i][i] += 2.0;
        P2Fp[i][i] += 2.0;
    }

    psio_->write_entry(PSIF_DFMP2_AIA, "P_pq", (char*)P2p[0], sizeof(double) * nmo * nmo);
    psio_->write_entry(PSIF_DFMP2_AIA, "W", (char*)Wp[0], sizeof(double) * nmo * nmo);

    // => Factorize the P matrix <= //

    P2F->scale(0.5);
    auto factor = P2F->partial_square_root(options_.get_double("DFMP2_P_TOLERANCE"));
    P2F->scale(2.0);

    auto P1 = factor.first;
    auto N1 = factor.second;
    auto P1p = P1->pointer();
    auto N1p = N1->pointer();

    // => Back-transform <= //

    auto T1 = std::make_shared<Matrix>("T", nmo, nso);
    auto PAO = std::make_shared<Matrix>("P AO", nso, nso);
    auto PFAO = std::make_shared<Matrix>("PF AO", nso, nso);
    auto WAO = std::make_shared<Matrix>("W AO", nso, nso);
    auto P1AO = std::make_shared<Matrix>("P1 AO", nso, P1->colspi()[0]);
    auto N1AO = std::make_shared<Matrix>("N1 AO", nso, N1->colspi()[0]);

    auto T1p = T1->pointer();
    auto PAOp = PAO->pointer();
    auto PFAOp = PFAO->pointer();
    auto WAOp = WAO->pointer();
    auto P1AOp = P1AO->pointer();
    auto N1AOp = N1AO->pointer();

    C_DGEMM('N', 'T', nmo, nso, nmo, 1.0, P2p[0], nmo, Cp[0], nmo, 0.0, T1p[0], nso);
    C_DGEMM('N', 'N', nso, nso, nmo, 1.0, Cp[0], nmo, T1p[0], nso, 0.0, PAOp[0], nso);

    C_DGEMM('N', 'T', nmo, nso, nmo, 1.0, P2Fp[0], nmo, Cp[0], nmo, 0.0, T1p[0], nso);
    C_DGEMM('N', 'N', nso, nso, nmo, 1.0, Cp[0], nmo, T1p[0], nso, 0.0, PFAOp[0], nso);

    C_DGEMM('N', 'T', nmo, nso, nmo, 1.0, Wp[0], nmo, Cp[0], nmo, 0.0, T1p[0], nso);
    C_DGEMM('N', 'N', nso, nso, nmo, 1.0, Cp[0], nmo, T1p[0], nso, 0.0, WAOp[0], nso);

    if (P1->colspi()[0]) {
        C_DGEMM('N', 'N', nso, P1->colspi()[0], nmo, 1.0, Cp[0], nmo, P1p[0], P1->colspi()[0], 0.0, P1AOp[0],
                P1->colspi()[0]);
    }

    if (N1->colspi()[0]) {
        C_DGEMM('N', 'N', nso, N1->colspi()[0], nmo, 1.0, Cp[0], nmo, N1p[0], N1->colspi()[0], 0.0, N1AOp[0],
                N1->colspi()[0]);
    }

    // => Random extra drivers for the JK gradients <= //

    SharedMatrix D(PAO->clone());
    auto Dp = D->pointer();
    C_DGEMM('N', 'T', nso, nso, nocc, 2.0, Coccp[0], nocc, Coccp[0], nocc, 0.0, Dp[0], nso);

    SharedMatrix Ds(D->clone());
    Ds->scale(0.5);

    SharedMatrix PFAOs(PFAO->clone());
    PFAOs->scale(0.5);

    auto mints = std::make_shared<MintsHelper>(basisset_, options_);

    // => Gogo Gradients <= //

    std::vector<std::string> gradient_terms;
    gradient_terms.push_back("Nuclear");
    gradient_terms.push_back("Core");
    gradient_terms.push_back("Overlap");
    gradient_terms.push_back("Coulomb");
    gradient_terms.push_back("Exchange");
    gradient_terms.push_back("Correlation");
    gradient_terms.push_back("Total");

    // => Sizings <= //
    auto natom = molecule_->natom();

    // => Nuclear Gradient <= //
    gradients_["Nuclear"] = SharedMatrix(molecule_->nuclear_repulsion_energy_deriv1(dipole_field_strength_).clone());
    gradients_["Nuclear"]->set_name("Nuclear Gradient");

    // => Kinetic Gradient <= //
    timer_on("Grad: V T Perturb");
    gradients_["Core"] = mints->core_hamiltonian_grad(PAO);
    timer_off("Grad: V T Perturb");

    // If an external field exists, add it to the one-electron Hamiltonian
    if (external_pot_) {
        gradient_terms.push_back("External Potential");
        timer_on("Grad: External");
        gradients_["External Potential"] = external_pot_->computePotentialGradients(basisset_, PAO);
        timer_off("Grad: External");
    }  // end external

    // => Overlap Gradient <= //
    timer_on("Grad: S");
    gradients_["Overlap"] = mints->overlap_grad(WAO);
    gradients_["Overlap"]->scale(-1.0);
    timer_off("Grad: S");

    // => Two-Electron Gradient <= //

    timer_on("Grad: JK");

    auto jk = CorrGrad::build_CorrGrad(mintshelper_);
    jk->set_memory((size_t)(options_.get_double("SCF_MEM_SAFETY_FACTOR") * memory_ / 8L));

    jk->set_Ca(Cocc);
    jk->set_Cb(Cocc);
    jk->set_La(P1AO);
    jk->set_Lb(P1AO);
    jk->set_Ra(N1AO);
    jk->set_Rb(N1AO);
    jk->set_Da(Ds);
    jk->set_Db(Ds);
    jk->set_Dt(D);
    jk->set_Pa(PFAOs);
    jk->set_Pb(PFAOs);
    jk->set_Pt(PFAO);

    jk->print_header();
    jk->compute_gradient();

    auto& jk_gradients = jk->gradients();
    gradients_["Coulomb"] = jk_gradients["Coulomb"];
    gradients_["Exchange"] = jk_gradients["Exchange"];
    gradients_["Exchange"]->scale(-1.0);

    timer_off("Grad: JK");

    // => Correlation Gradient (Previously computed) <= //

    auto correlation = SharedMatrix(gradients_["Nuclear"]->clone());
    correlation->zero();
    correlation->add(gradients_["(A|mn)^x"]);
    correlation->add(gradients_["(A|B)^x"]);
    gradients_["Correlation"] = correlation;
    gradients_["Correlation"]->set_name("Correlation Gradient");

    // => Total Gradient <= //
    auto total = SharedMatrix(gradients_["Nuclear"]->clone());
    total->zero();

    for (int i = 0; i < gradient_terms.size(); i++) {
        if (gradients_.count(gradient_terms[i])) {
            total->add(gradients_[gradient_terms[i]]);
        }
    }

    gradients_["Total"] = total;
    gradients_["Total"]->set_name("Total Gradient");

    // => Finalize <= //

    psio_->close(PSIF_DFMP2_AIA, 1);
}

UDFMP2::UDFMP2(SharedWavefunction ref_wfn, Options& options, std::shared_ptr<PSIO> psio)
    : DFMP2(ref_wfn, options, psio) {
    common_init();
}
UDFMP2::~UDFMP2() {}
void UDFMP2::common_init() {
    Caocc_a_ = Ca_subset("AO", "ACTIVE_OCC");
    Cavir_a_ = Ca_subset("AO", "ACTIVE_VIR");
    Caocc_b_ = Cb_subset("AO", "ACTIVE_OCC");
    Cavir_b_ = Cb_subset("AO", "ACTIVE_VIR");

    eps_aocc_a_ = epsilon_a_subset("AO", "ACTIVE_OCC");
    eps_avir_a_ = epsilon_a_subset("AO", "ACTIVE_VIR");
    eps_aocc_b_ = epsilon_b_subset("AO", "ACTIVE_OCC");
    eps_avir_b_ = epsilon_b_subset("AO", "ACTIVE_VIR");
}
void UDFMP2::print_header() {
    int nthread = 1;
#ifdef _OPENMP
    nthread = Process::environment.get_n_threads();
#endif

    outfile->Printf("\t --------------------------------------------------------\n");
    outfile->Printf("\t                          DF-MP2                         \n");
    outfile->Printf("\t      2nd-Order Density-Fitted Moller-Plesset Theory     \n");
    outfile->Printf("\t              UMP2 Wavefunction, %3d Threads             \n", nthread);
    outfile->Printf("\t                                                         \n");
    outfile->Printf("\t        Rob Parrish, Justin Turney, Andy Simmonett,      \n");
    outfile->Printf("\t           Ed Hohenstein, and C. David Sherrill          \n");
    outfile->Printf("\t --------------------------------------------------------\n");
    outfile->Printf("\n");

    int focc_a = frzcpi_.sum();
    int fvir_a = frzvpi_.sum();
    int aocc_a = Caocc_a_->colspi()[0];
    int avir_a = Cavir_a_->colspi()[0];
    int occ_a = focc_a + aocc_a;
    int vir_a = fvir_a + avir_a;

    int focc_b = frzcpi_.sum();
    int fvir_b = frzvpi_.sum();
    int aocc_b = Caocc_b_->colspi()[0];
    int avir_b = Cavir_b_->colspi()[0];
    int occ_b = focc_b + aocc_b;
    int vir_b = fvir_b + avir_b;

    outfile->Printf("\t --------------------------------------------------------\n");
    outfile->Printf("\t                 NBF = %5d, NAUX = %5d\n", basisset_->nbf(), ribasis_->nbf());
    outfile->Printf("\t --------------------------------------------------------\n");
    outfile->Printf("\t %7s %7s %7s %7s %7s %7s %7s\n", "CLASS", "FOCC", "OCC", "AOCC", "AVIR", "VIR", "FVIR");
    outfile->Printf("\t %7s %7d %7d %7d %7d %7d %7d\n", "ALPHA", focc_a, occ_a, aocc_a, avir_a, vir_a, fvir_a);
    outfile->Printf("\t %7s %7d %7d %7d %7d %7d %7d\n", "BETA", focc_b, occ_b, aocc_b, avir_b, vir_b, fvir_b);
    outfile->Printf("\t --------------------------------------------------------\n\n");
}
void UDFMP2::form_Aia() {
    // ERI objects
    int nthread = 1;
#ifdef _OPENMP
    if (options_.get_int("DF_INTS_NUM_THREADS") == 0) {
        nthread = Process::environment.get_n_threads();
    } else {
        nthread = options_.get_int("DF_INTS_NUM_THREADS");
    }
#endif

    IntegralFactory factory(ribasis_, BasisSet::zero_ao_basis_set(), basisset_, basisset_);
    std::vector<std::shared_ptr<TwoBodyAOInt> > eri;
    std::vector<const double*> buffer;
    for (int thread = 0; thread < nthread; thread++) {
        eri.push_back(std::shared_ptr<TwoBodyAOInt>(factory.eri()));
        buffer.push_back(eri[thread]->buffer());
    }

    // Schwarz Sieve
    const auto& shell_pairs = eri[0]->shell_pairs();
    const size_t npairs = shell_pairs.size();

    // Sizing
    int nso = basisset_->nbf();
    int naux = ribasis_->nbf();
    int naocc_a = Caocc_a_->colspi()[0];
    int navir_a = Cavir_a_->colspi()[0];
    int naocc_b = Caocc_b_->colspi()[0];
    int navir_b = Cavir_b_->colspi()[0];
    int naocc = (naocc_a > naocc_b ? naocc_a : naocc_b);
    int navir = (navir_a > navir_b ? navir_a : navir_b);
    int maxQ = ribasis_->max_function_per_shell();

    // Max block size in naux
    size_t Amn_cost_per_row = nso * (size_t)nso;
    size_t Ami_cost_per_row = nso * (size_t)naocc;
    size_t Aia_cost_per_row = naocc * (size_t)navir;
    size_t total_cost_per_row = Amn_cost_per_row + Ami_cost_per_row + Aia_cost_per_row;
    size_t doubles = ((size_t)(options_.get_double("DFMP2_MEM_FACTOR") * memory_ / 8L));
    size_t max_temp = doubles / (total_cost_per_row);
    int max_naux = (max_temp > (size_t)naux ? naux : max_temp);
    max_naux = (max_naux < maxQ ? maxQ : max_naux);

    // Block extents
    std::vector<int> block_Q_starts;
    int counter = 0;
    block_Q_starts.push_back(0);
    for (int Q = 0; Q < ribasis_->nshell(); Q++) {
        int nQ = ribasis_->shell(Q).nfunction();
        if (counter + nQ > max_naux) {
            counter = 0;
            block_Q_starts.push_back(Q);
        }
        counter += nQ;
    }
    block_Q_starts.push_back(ribasis_->nshell());
    // block_status(block_Q_starts, __FILE__,__LINE__);

    // Tensor blocks
    auto Amn = std::make_shared<Matrix>("(A|mn) Block", max_naux, nso * (size_t)nso);
    auto Ami = std::make_shared<Matrix>("(A|mi) Block", max_naux, nso * (size_t)naocc);
    auto Aia = std::make_shared<Matrix>("(A|ia) Block", max_naux, naocc * (size_t)navir);
    auto Amnp = Amn->pointer();
    auto Amip = Ami->pointer();
    auto Aiap = Aia->pointer();

    // C Matrices
    auto Caoccap = Caocc_a_->pointer();
    auto Cavirap = Cavir_a_->pointer();
    auto Caoccbp = Caocc_b_->pointer();
    auto Cavirbp = Cavir_b_->pointer();

    psio_->open(PSIF_DFMP2_AIA, PSIO_OPEN_NEW);
    psio_address next_AIA = PSIO_ZERO;
    psio_->open(PSIF_DFMP2_QIA, PSIO_OPEN_NEW);
    psio_address next_QIA = PSIO_ZERO;

    // Loop over blocks of Qshell
    for (int block = 0; block < block_Q_starts.size() - 1; block++) {
        // Block sizing/offsets
        int Qstart = block_Q_starts[block];
        int Qstop = block_Q_starts[block + 1];
        int qoff = ribasis_->shell(Qstart).function_index();
        int nrows = (Qstop == ribasis_->nshell()
                         ? ribasis_->nbf() - ribasis_->shell(Qstart).function_index()
                         : ribasis_->shell(Qstop).function_index() - ribasis_->shell(Qstart).function_index());

        // Clear Amn for Schwarz sieve
        ::memset((void*)Amnp[0], '\0', sizeof(double) * nrows * nso * nso);

        // Compute TEI tensor block (A|mn)
        timer_on("DFMP2 (A|mn)");
#pragma omp parallel for schedule(dynamic) num_threads(nthread)
        for (long int QMN = 0L; QMN < (Qstop - Qstart) * (size_t)npairs; QMN++) {
            int thread = 0;
#ifdef _OPENMP
            thread = omp_get_thread_num();
#endif

            int Q = QMN / npairs + Qstart;
            int MN = QMN % npairs;

            auto pair = shell_pairs[MN];
            int M = pair.first;
            int N = pair.second;

            int nq = ribasis_->shell(Q).nfunction();
            int nm = basisset_->shell(M).nfunction();
            int nn = basisset_->shell(N).nfunction();

            int sq = ribasis_->shell(Q).function_index();
            int sm = basisset_->shell(M).function_index();
            int sn = basisset_->shell(N).function_index();

            eri[thread]->compute_shell(Q, 0, M, N);
            buffer[thread] = eri[thread]->buffer();

            for (int oq = 0; oq < nq; oq++) {
                for (int om = 0; om < nm; om++) {
                    for (int on = 0; on < nn; on++) {
                        Amnp[sq + oq - qoff][(om + sm) * nso + (on + sn)] =
                            Amnp[sq + oq - qoff][(on + sn) * nso + (om + sm)] =
                                buffer[thread][oq * nm * nn + om * nn + on];
                    }
                }
            }
        }
        timer_off("DFMP2 (A|mn)");

        // => Alpha Case <= //

        // Compute (A|mi) tensor block (A|mn) C_ni
        timer_on("DFMP2 (A|mn)C_mi");
        C_DGEMM('N', 'N', nrows * (size_t)nso, naocc_a, nso, 1.0, Amnp[0], nso, Caoccap[0], naocc_a, 0.0, Amip[0],
                naocc);
        timer_off("DFMP2 (A|mn)C_mi");

        // Compute (A|ia) tensor block (A|ia) = (A|mi) C_ma
        timer_on("DFMP2 (A|mi)C_na");
#pragma omp parallel for
        for (int row = 0; row < nrows; row++) {
            C_DGEMM('T', 'N', naocc_a, navir_a, nso, 1.0, Amip[row], naocc, Cavirap[0], navir_a, 0.0,
                    &Aiap[0][row * (size_t)naocc_a * navir_a], navir_a);
        }
        timer_off("DFMP2 (A|mi)C_na");

        // Stripe (A|ia) out to disk
        timer_on("DFMP2 Aia Write");
        psio_->write(PSIF_DFMP2_AIA, "A(Q|ia)", (char*)Aiap[0], sizeof(double) * nrows * naocc_a * navir_a, next_AIA,
                     &next_AIA);
        timer_off("DFMP2 Aia Write");

        // => Beta Case <= //

        // Compute (A|mi) tensor block (A|mn) C_ni
        timer_on("DFMP2 (A|mn)C_mi");
        C_DGEMM('N', 'N', nrows * (size_t)nso, naocc_b, nso, 1.0, Amnp[0], nso, Caoccbp[0], naocc_b, 0.0, Amip[0],
                naocc);
        timer_off("DFMP2 (A|mn)C_mi");

        // Compute (A|ia) tensor block (A|ia) = (A|mi) C_ma
        timer_on("DFMP2 (A|mi)C_na");
#pragma omp parallel for
        for (int row = 0; row < nrows; row++) {
            C_DGEMM('T', 'N', naocc_b, navir_b, nso, 1.0, Amip[row], naocc, Cavirbp[0], navir_b, 0.0,
                    &Aiap[0][row * (size_t)naocc_b * navir_b], navir_b);
        }
        timer_off("DFMP2 (A|mi)C_na");

        // Stripe (A|ia) out to disk
        timer_on("DFMP2 Aia Write");
        psio_->write(PSIF_DFMP2_QIA, "A(Q|ia)", (char*)Aiap[0], sizeof(double) * nrows * naocc_b * navir_b, next_QIA,
                     &next_QIA);
        timer_off("DFMP2 Aia Write");
    }

    psio_->close(PSIF_DFMP2_AIA, 1);
    psio_->close(PSIF_DFMP2_QIA, 1);
}
void UDFMP2::form_Bia() {
    SharedMatrix Jm12 = form_inverse_metric();
    apply_fitting(Jm12, PSIF_DFMP2_AIA, ribasis_->nbf(), Caocc_a_->colspi()[0] * (size_t)Cavir_a_->colspi()[0]);
    apply_fitting(Jm12, PSIF_DFMP2_QIA, ribasis_->nbf(), Caocc_b_->colspi()[0] * (size_t)Cavir_b_->colspi()[0]);
}
void UDFMP2::form_Bia_Cia() {
    SharedMatrix Jm12 = form_inverse_metric();
    apply_fitting(Jm12, PSIF_DFMP2_AIA, ribasis_->nbf(), Caocc_a_->colspi()[0] * (size_t)Cavir_a_->colspi()[0]);
    apply_fitting(Jm12, PSIF_DFMP2_QIA, ribasis_->nbf(), Caocc_b_->colspi()[0] * (size_t)Cavir_b_->colspi()[0]);
    apply_fitting_grad(Jm12, PSIF_DFMP2_AIA, ribasis_->nbf(), Caocc_a_->colspi()[0] * (size_t)Cavir_a_->colspi()[0]);
    apply_fitting_grad(Jm12, PSIF_DFMP2_QIA, ribasis_->nbf(), Caocc_b_->colspi()[0] * (size_t)Cavir_b_->colspi()[0]);
}
void UDFMP2::form_Bia_transpose() { throw PSIEXCEPTION("UDFMP2: Gradients not yet implemented"); }
void UDFMP2::form_energy() {
    // Energy registers
    double e_ss = 0.0;
    double e_os = 0.0;

    /* => AA Terms <= */ {
        // Sizing
        int naux = ribasis_->nbf();
        int naocc = Caocc_a_->colspi()[0];
        int navir = Cavir_a_->colspi()[0];

        // Thread considerations
        int nthread = 1;
#ifdef _OPENMP
        nthread = Process::environment.get_n_threads();
#endif

        // Memory
        size_t Iab_memory = navir * (size_t)navir;
        size_t Qa_memory = naux * (size_t)navir;
        size_t doubles = ((size_t)(options_.get_double("DFMP2_MEM_FACTOR") * memory_ / 8L));
        if (doubles < nthread * Iab_memory) {
            throw PSIEXCEPTION("DFMP2: Insufficient memory for Iab buffers. Reduce OMP Threads or increase memory.");
        }
        size_t remainder = doubles - nthread * Iab_memory;
        size_t max_i = remainder / (2L * Qa_memory);
        max_i = (max_i > naocc ? naocc : max_i);
        max_i = (max_i < 1L ? 1L : max_i);

        // Blocks
        std::vector<size_t> i_starts;
        i_starts.push_back(0L);
        for (size_t i = 0; i < naocc; i += max_i) {
            if (i + max_i >= naocc) {
                i_starts.push_back(naocc);
            } else {
                i_starts.push_back(i + max_i);
            }
        }
        // block_status(i_starts, __FILE__,__LINE__);

        // Tensor blocks
        auto Bia = std::make_shared<Matrix>("B(ia|Q)", max_i * (size_t)navir, naux);
        auto Bjb = std::make_shared<Matrix>("B(jb|Q)", max_i * (size_t)navir, naux);
        double** Biap = Bia->pointer();
        double** Bjbp = Bjb->pointer();

        std::vector<SharedMatrix> Iab;
        for (int i = 0; i < nthread; i++) {
            Iab.push_back(std::make_shared<Matrix>("Iab", navir, navir));
        }

        double* eps_aoccp = eps_aocc_a_->pointer();
        double* eps_avirp = eps_avir_a_->pointer();

        // Loop through pairs of blocks
        psio_->open(PSIF_DFMP2_AIA, PSIO_OPEN_OLD);
        psio_address next_BIA = PSIO_ZERO;
        for (int block_i = 0; block_i < i_starts.size() - 1; block_i++) {
            // Sizing
            size_t istart = i_starts[block_i];
            size_t istop = i_starts[block_i + 1];
            size_t ni = istop - istart;

            // Read iaQ chunk
            timer_on("DFMP2 Bia Read");
            next_BIA = psio_get_address(PSIO_ZERO, sizeof(double) * (istart * navir * naux));
            psio_->read(PSIF_DFMP2_AIA, "B(ia|Q)", (char*)Biap[0], sizeof(double) * (ni * navir * naux), next_BIA,
                        &next_BIA);
            timer_off("DFMP2 Bia Read");

            for (int block_j = 0; block_j <= block_i; block_j++) {
                // Sizing
                size_t jstart = i_starts[block_j];
                size_t jstop = i_starts[block_j + 1];
                size_t nj = jstop - jstart;

                // Read iaQ chunk (if unique)
                timer_on("DFMP2 Bia Read");
                if (block_i == block_j) {
                    ::memcpy((void*)Bjbp[0], (void*)Biap[0], sizeof(double) * (ni * navir * naux));
                } else {
                    next_BIA = psio_get_address(PSIO_ZERO, sizeof(double) * (jstart * navir * naux));
                    psio_->read(PSIF_DFMP2_AIA, "B(ia|Q)", (char*)Bjbp[0], sizeof(double) * (nj * navir * naux),
                                next_BIA, &next_BIA);
                }
                timer_off("DFMP2 Bia Read");

#pragma omp parallel for schedule(dynamic) num_threads(nthread) reduction(+ : e_ss)
                for (long int ij = 0L; ij < ni * nj; ij++) {
                    // Sizing
                    size_t i = ij / nj + istart;
                    size_t j = ij % nj + jstart;
                    if (j > i) continue;

                    double perm_factor = (i == j ? 1.0 : 2.0);

                    // Which thread is this?
                    int thread = 0;
#ifdef _OPENMP
                    thread = omp_get_thread_num();
#endif
                    double** Iabp = Iab[thread]->pointer();

                    // Form the integral block (ia|jb) = (ia|Q)(Q|jb)
                    C_DGEMM('N', 'T', navir, navir, naux, 1.0, Biap[(i - istart) * navir], naux,
                            Bjbp[(j - jstart) * navir], naux, 0.0, Iabp[0], navir);

                    // Add the MP2 energy contributions
                    for (int a = 0; a < navir; a++) {
                        for (int b = 0; b < navir; b++) {
                            double iajb = Iabp[a][b];
                            double ibja = Iabp[b][a];
                            double denom = -perm_factor / (eps_avirp[a] + eps_avirp[b] - eps_aoccp[i] - eps_aoccp[j]);

                            e_ss += 0.5 * (iajb * iajb - iajb * ibja) * denom;
                        }
                    }
                }
            }
        }
        psio_->close(PSIF_DFMP2_AIA, 1);

    /* End AA Terms */ }

    /* => BB Terms <= */ {
        // Sizing
        int naux = ribasis_->nbf();
        int naocc = Caocc_b_->colspi()[0];
        int navir = Cavir_b_->colspi()[0];

        // Thread considerations
        int nthread = 1;
#ifdef _OPENMP
        nthread = Process::environment.get_n_threads();
#endif

        // Memory
        size_t Iab_memory = navir * (size_t)navir;
        size_t Qa_memory = naux * (size_t)navir;
        size_t doubles = ((size_t)(options_.get_double("DFMP2_MEM_FACTOR") * memory_ / 8L));
        if (doubles < nthread * Iab_memory) {
            throw PSIEXCEPTION("DFMP2: Insufficient memory for Iab buffers. Reduce OMP Threads or increase memory.");
        }
        size_t remainder = doubles - nthread * Iab_memory;
        size_t max_i = remainder / (2L * Qa_memory);
        max_i = (max_i > naocc ? naocc : max_i);
        max_i = (max_i < 1L ? 1L : max_i);

        // Blocks
        std::vector<size_t> i_starts;
        i_starts.push_back(0L);
        for (size_t i = 0; i < naocc; i += max_i) {
            if (i + max_i >= naocc) {
                i_starts.push_back(naocc);
            } else {
                i_starts.push_back(i + max_i);
            }
        }
        // block_status(i_starts, __FILE__,__LINE__);

        // Tensor blocks
        auto Bia = std::make_shared<Matrix>("B(ia|Q)", max_i * (size_t)navir, naux);
        auto Bjb = std::make_shared<Matrix>("Q(jb|Q)", max_i * (size_t)navir, naux);
        double** Biap = Bia->pointer();
        double** Bjbp = Bjb->pointer();

        std::vector<SharedMatrix> Iab;
        for (int i = 0; i < nthread; i++) {
            Iab.push_back(std::make_shared<Matrix>("Iab", navir, navir));
        }

        double* eps_aoccp = eps_aocc_b_->pointer();
        double* eps_avirp = eps_avir_b_->pointer();

        // Loop through pairs of blocks
        psio_->open(PSIF_DFMP2_QIA, PSIO_OPEN_OLD);
        psio_address next_BIA = PSIO_ZERO;
        for (int block_i = 0; block_i < i_starts.size() - 1; block_i++) {
            // Sizing
            size_t istart = i_starts[block_i];
            size_t istop = i_starts[block_i + 1];
            size_t ni = istop - istart;

            // Read iaQ chunk
            timer_on("DFMP2 Bia Read");
            next_BIA = psio_get_address(PSIO_ZERO, sizeof(double) * (istart * navir * naux));
            psio_->read(PSIF_DFMP2_QIA, "B(ia|Q)", (char*)Biap[0], sizeof(double) * (ni * navir * naux), next_BIA,
                        &next_BIA);
            timer_off("DFMP2 Bia Read");

            for (int block_j = 0; block_j <= block_i; block_j++) {
                // Sizing
                size_t jstart = i_starts[block_j];
                size_t jstop = i_starts[block_j + 1];
                size_t nj = jstop - jstart;

                // Read iaQ chunk (if unique)
                timer_on("DFMP2 Bia Read");
                if (block_i == block_j) {
                    ::memcpy((void*)Bjbp[0], (void*)Biap[0], sizeof(double) * (ni * navir * naux));
                } else {
                    next_BIA = psio_get_address(PSIO_ZERO, sizeof(double) * (jstart * navir * naux));
                    psio_->read(PSIF_DFMP2_QIA, "B(ia|Q)", (char*)Bjbp[0], sizeof(double) * (nj * navir * naux),
                                next_BIA, &next_BIA);
                }
                timer_off("DFMP2 Bia Read");

#pragma omp parallel for schedule(dynamic) num_threads(nthread) reduction(+ : e_ss)
                for (long int ij = 0L; ij < ni * nj; ij++) {
                    // Sizing
                    size_t i = ij / nj + istart;
                    size_t j = ij % nj + jstart;
                    if (j > i) continue;

                    double perm_factor = (i == j ? 1.0 : 2.0);

                    // Which thread is this?
                    int thread = 0;
#ifdef _OPENMP
                    thread = omp_get_thread_num();
#endif
                    double** Iabp = Iab[thread]->pointer();

                    // Form the integral block (ia|jb) = (ia|Q)(Q|jb)
                    C_DGEMM('N', 'T', navir, navir, naux, 1.0, Biap[(i - istart) * navir], naux,
                            Bjbp[(j - jstart) * navir], naux, 0.0, Iabp[0], navir);

                    // Add the MP2 energy contributions
                    for (int a = 0; a < navir; a++) {
                        for (int b = 0; b < navir; b++) {
                            double iajb = Iabp[a][b];
                            double ibja = Iabp[b][a];
                            double denom = -perm_factor / (eps_avirp[a] + eps_avirp[b] - eps_aoccp[i] - eps_aoccp[j]);

                            e_ss += 0.5 * (iajb * iajb - iajb * ibja) * denom;
                        }
                    }
                }
            }
        }
        psio_->close(PSIF_DFMP2_QIA, 1);

    /* End BB Terms */ }

    /* => AB Terms <= */ {
        // Sizing
        int naux = ribasis_->nbf();
        int naocc_a = Caocc_a_->colspi()[0];
        int navir_a = Cavir_a_->colspi()[0];
        int naocc_b = Caocc_b_->colspi()[0];
        int navir_b = Cavir_b_->colspi()[0];
        int naocc = (naocc_a > naocc_b ? naocc_a : naocc_b);
        int navir = (navir_a > navir_b ? navir_a : navir_b);

        // Thread considerations
        int nthread = 1;
#ifdef _OPENMP
        nthread = Process::environment.get_n_threads();
#endif

        // Memory
        size_t Iab_memory = navir_a * (size_t)navir_b;
        size_t Qa_memory = naux * (size_t)navir_a;
        size_t Qb_memory = naux * (size_t)navir_b;
        size_t doubles = ((size_t)(options_.get_double("DFMP2_MEM_FACTOR") * memory_ / 8L));
        if (doubles < nthread * Iab_memory) {
            throw PSIEXCEPTION("DFMP2: Insufficient memory for Iab buffers. Reduce OMP Threads or increase memory.");
        }
        size_t remainder = doubles - nthread * Iab_memory;
        size_t max_i = remainder / (Qa_memory + Qb_memory);
        max_i = (max_i > naocc ? naocc : max_i);
        max_i = (max_i < 1L ? 1L : max_i);

        // Blocks
        std::vector<size_t> i_starts_a;
        i_starts_a.push_back(0L);
        for (size_t i = 0; i < naocc_a; i += max_i) {
            if (i + max_i >= naocc_a) {
                i_starts_a.push_back(naocc_a);
            } else {
                i_starts_a.push_back(i + max_i);
            }
        }
        std::vector<size_t> i_starts_b;
        i_starts_b.push_back(0L);
        for (size_t i = 0; i < naocc_b; i += max_i) {
            if (i + max_i >= naocc_b) {
                i_starts_b.push_back(naocc_b);
            } else {
                i_starts_b.push_back(i + max_i);
            }
        }

        // Tensor blocks
        auto Bia = std::make_shared<Matrix>("B(ia|Q)", max_i * (size_t)navir_a, naux);
        auto Bjb = std::make_shared<Matrix>("B(jb|Q)", max_i * (size_t)navir_b, naux);
        double** Biap = Bia->pointer();
        double** Bjbp = Bjb->pointer();

        std::vector<SharedMatrix> Iab;
        for (int i = 0; i < nthread; i++) {
            Iab.push_back(std::make_shared<Matrix>("Iab", navir_a, navir_b));
        }

        double* eps_aoccap = eps_aocc_a_->pointer();
        double* eps_avirap = eps_avir_a_->pointer();
        double* eps_aoccbp = eps_aocc_b_->pointer();
        double* eps_avirbp = eps_avir_b_->pointer();

        // Loop through pairs of blocks
        psio_->open(PSIF_DFMP2_AIA, PSIO_OPEN_OLD);
        psio_->open(PSIF_DFMP2_QIA, PSIO_OPEN_OLD);
        psio_address next_BIAa = PSIO_ZERO;
        psio_address next_BIAb = PSIO_ZERO;
        for (int block_i = 0; block_i < i_starts_a.size() - 1; block_i++) {
            // Sizing
            size_t istart = i_starts_a[block_i];
            size_t istop = i_starts_a[block_i + 1];
            size_t ni = istop - istart;

            // Read iaQ chunk
            timer_on("DFMP2 Bia Read");
            next_BIAa = psio_get_address(PSIO_ZERO, sizeof(double) * (istart * navir_a * naux));
            psio_->read(PSIF_DFMP2_AIA, "B(ia|Q)", (char*)Biap[0], sizeof(double) * (ni * navir_a * naux), next_BIAa,
                        &next_BIAa);
            timer_off("DFMP2 Bia Read");

            for (int block_j = 0; block_j < i_starts_b.size() - 1; block_j++) {
                // Sizing
                size_t jstart = i_starts_b[block_j];
                size_t jstop = i_starts_b[block_j + 1];
                size_t nj = jstop - jstart;

                // Read iaQ chunk
                timer_on("DFMP2 Bia Read");
                next_BIAb = psio_get_address(PSIO_ZERO, sizeof(double) * (jstart * navir_b * naux));
                psio_->read(PSIF_DFMP2_QIA, "B(ia|Q)", (char*)Bjbp[0], sizeof(double) * (nj * navir_b * naux), next_BIAb,
                            &next_BIAb);
                timer_off("DFMP2 Bia Read");

#pragma omp parallel for schedule(dynamic) num_threads(nthread) reduction(+ : e_os)
                for (long int ij = 0L; ij < ni * nj; ij++) {
                    // Sizing
                    size_t i = ij / nj + istart;
                    size_t j = ij % nj + jstart;

                    // Which thread is this?
                    int thread = 0;
#ifdef _OPENMP
                    thread = omp_get_thread_num();
#endif
                    double** Iabp = Iab[thread]->pointer();

                    // Form the integral block (ia|jb) = (ia|Q)(Q|jb)
                    C_DGEMM('N', 'T', navir_a, navir_b, naux, 1.0, Biap[(i - istart) * navir_a], naux,
                            Bjbp[(j - jstart) * navir_b], naux, 0.0, Iabp[0], navir_b);

                    // Add the MP2 energy contributions
                    for (int a = 0; a < navir_a; a++) {
                        for (int b = 0; b < navir_b; b++) {
                            double iajb = Iabp[a][b];
                            double denom = -1.0 / (eps_avirap[a] + eps_avirbp[b] - eps_aoccap[i] - eps_aoccbp[j]);
                            e_os += (iajb * iajb) * denom;
                        }
                    }
                }
            }
        }
        psio_->close(PSIF_DFMP2_AIA, 0);
        psio_->close(PSIF_DFMP2_QIA, 0);

    /* End AB Terms */ }

    variables_["MP2 SAME-SPIN CORRELATION ENERGY"] = e_ss;
    variables_["MP2 OPPOSITE-SPIN CORRELATION ENERGY"] = e_os;
}
void UDFMP2::form_Pab() { throw PSIEXCEPTION("UDFMP2: Gradients not yet implemented"); }
void UDFMP2::form_Pij() { throw PSIEXCEPTION("UDFMP2: Gradients not yet implemented"); }
void UDFMP2::form_gamma() { throw PSIEXCEPTION("UDFMP2: Gradients not yet implemented"); }
void UDFMP2::form_G_transpose() { throw PSIEXCEPTION("UDFMP2: Gradients not yet implemented"); }
void UDFMP2::form_AB_x_terms() { throw PSIEXCEPTION("UDFMP2: Gradients not yet implemented"); }
void UDFMP2::form_Amn_x_terms() { throw PSIEXCEPTION("UDFMP2: Gradients not yet implemented"); }
void UDFMP2::form_L() { throw PSIEXCEPTION("UDFMP2: Gradients not yet implemented"); }
void UDFMP2::form_P() { throw PSIEXCEPTION("UDFMP2: Gradients not yet implemented"); }
void UDFMP2::form_W() { throw PSIEXCEPTION("UDFMP2: Gradients not yet implemented"); }
void UDFMP2::form_Z() { throw PSIEXCEPTION("UDFMP2: Gradients not yet implemented"); }
void UDFMP2::form_gradient() { throw PSIEXCEPTION("UDFMP2: Gradients not yet implemented"); }

RODFMP2::RODFMP2(SharedWavefunction ref_wfn, Options& options, std::shared_ptr<PSIO> psio)
    : UDFMP2(ref_wfn, options, psio) {
    common_init();
}
RODFMP2::~RODFMP2() {}
void RODFMP2::common_init() {}
void RODFMP2::print_header() {
    int nthread = 1;
#ifdef _OPENMP
    nthread = Process::environment.get_n_threads();
#endif

    outfile->Printf("\t --------------------------------------------------------\n");
    outfile->Printf("\t                          DF-MP2                         \n");
    outfile->Printf("\t      2nd-Order Density-Fitted Moller-Plesset Theory     \n");
    outfile->Printf("\t          ROHF-MBPT(2) Wavefunction, %3d Threads         \n", nthread);
    outfile->Printf("\t                                                         \n");
    outfile->Printf("\t        Rob Parrish, Justin Turney, Andy Simmonett,      \n");
    outfile->Printf("\t           Ed Hohenstein, and C. David Sherrill          \n");
    outfile->Printf("\t --------------------------------------------------------\n");
    outfile->Printf("\n");

    int focc_a = frzcpi_.sum();
    int fvir_a = frzvpi_.sum();
    int aocc_a = Caocc_a_->colspi()[0];
    int avir_a = Cavir_a_->colspi()[0];
    int occ_a = focc_a + aocc_a;
    int vir_a = fvir_a + avir_a;

    int focc_b = frzcpi_.sum();
    int fvir_b = frzvpi_.sum();
    int aocc_b = Caocc_b_->colspi()[0];
    int avir_b = Cavir_b_->colspi()[0];
    int occ_b = focc_b + aocc_b;
    int vir_b = fvir_b + avir_b;

    outfile->Printf("\t --------------------------------------------------------\n");
    outfile->Printf("\t                 NBF = %5d, NAUX = %5d\n", basisset_->nbf(), ribasis_->nbf());
    outfile->Printf("\t --------------------------------------------------------\n");
    outfile->Printf("\t %7s %7s %7s %7s %7s %7s %7s\n", "CLASS", "FOCC", "OCC", "AOCC", "AVIR", "VIR", "FVIR");
    outfile->Printf("\t %7s %7d %7d %7d %7d %7d %7d\n", "ALPHA", focc_a, occ_a, aocc_a, avir_a, vir_a, fvir_a);
    outfile->Printf("\t %7s %7d %7d %7d %7d %7d %7d\n", "BETA", focc_b, occ_b, aocc_b, avir_b, vir_b, fvir_b);
    outfile->Printf("\t --------------------------------------------------------\n\n");
}
}  // namespace dfmp2
}  // namespace psi
