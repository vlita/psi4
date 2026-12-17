"""cuEST DF-MP2 gradient on an exact (SCF_TYPE DIRECT) reference.

CPU Psi4 has no analytic DF-MP2 gradient for a non-DF reference, so the cuEST analytic gradient is checked against
a CPU finite difference of the same energy, E_HF(exact) + E_MP2(DF), and the energies against the CPU ones directly.
"""
import psi4
import pytest

from utils import *
from addons import uusing

pytestmark = [pytest.mark.psi, pytest.mark.api]

# Water dimer, no symmetry, so every gradient component is nontrivial
_GEOM = """
0 1
O  -1.551007  -0.114520   0.000000
H  -1.934259   0.762503   0.000000
H  -0.599677   0.040712   0.000000
O   1.350625   0.111469   0.000000
H   1.680398  -0.373741  -0.758561
H   1.680398  -0.373741   0.758561
units angstrom
symmetry c1
no_reorient
no_com
"""

_VARIABLES = {
    "scf": "SCF TOTAL ENERGY",
    "ss": "MP2 SAME-SPIN CORRELATION ENERGY",
    "os": "MP2 OPPOSITE-SPIN CORRELATION ENERGY",
    "total": "MP2 TOTAL ENERGY",
}

_ATOL_E = 1e-7
_ATOL_G = 1e-6


def _report(label, ref, gpu):
    """Print the CPU and cuEST results and their differences (visible with pytest -s)."""
    print(f"\n==> {label}: CPU vs cuEST <==")
    for key, name in (("scf", "SCF total"), ("ss", "MP2 SS"), ("os", "MP2 OS"), ("total", "MP2 total")):
        print(f"  {name:10s}  CPU {ref[key]: 18.12f}  cuEST {gpu[key]: 18.12f}  diff {gpu[key] - ref[key]: .3e}")

    diff = gpu["grad"] - ref["grad"]
    print(f"\n  {'atom':>4s} {'xyz':>3s} {'CPU findif':>18s} {'cuEST':>18s} {'cuEST - CPU':>12s}")
    for atom in range(diff.shape[0]):
        for xyz in range(3):
            print(f"  {atom:4d} {'xyz'[xyz]:>3s} {ref['grad'][atom, xyz]: 18.12f} {gpu['grad'][atom, xyz]: 18.12f} "
                  f"{diff[atom, xyz]: 12.3e}")
    print(f"\n  gradient max |diff| {abs(diff).max():.3e}   rms diff {(diff**2).mean()**0.5:.3e}   "
          f"max |CPU| {abs(ref['grad']).max():.3e}")


def _run_mp2_gradient(use_cuest, freeze_core, dertype):
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.core.clean_variables()
    psi4.core.set_num_threads(4)
    psi4.geometry(_GEOM)
    psi4.set_options({
        "basis": "def2-svp",
        "df_basis_mp2": "def2-svp-ri",
        "scf_type": "direct",
        # no DF pre-converge, so no DF tensor is ever built on either path
        "df_scf_guess": False,
        "mp2_type": "df",
        "qc_module": "dfmp2",
        "reference": "rhf",
        "freeze_core": freeze_core,
        "e_convergence": 1e-10,
        "d_convergence": 1e-10,
        "solver_convergence": 1e-9,
        "points": 5,
        "use_cuest": use_cuest,
        "cuest_mixed_precision": False,
    })
    if dertype == 0:
        # Energies from their own run at this geometry; the finite difference then supplies only the gradient
        psi4.energy("mp2")
        energies = {key: psi4.variable(var) for key, var in _VARIABLES.items()}
        grad = psi4.gradient("mp2", dertype=0)
        return {**energies, "grad": grad.np.copy()}

    grad = psi4.gradient("mp2", dertype=1)
    return {**{key: psi4.variable(var) for key, var in _VARIABLES.items()}, "grad": grad.np.copy()}


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.long
@pytest.mark.parametrize("freeze_core", [False, True], ids=["all_electron", "frozen_core"])
def test_cuest_dfmp2_gradient_exact_reference(freeze_core):
    cpu = _run_mp2_gradient(use_cuest=False, freeze_core=freeze_core, dertype=0)
    gpu = _run_mp2_gradient(use_cuest=True, freeze_core=freeze_core, dertype=1)

    _report(f"exact reference, freeze_core={freeze_core}", cpu, gpu)

    assert cpu["os"] < -1e-2 and cpu["ss"] < -1e-3
    assert abs(cpu["grad"]).max() > 1e-3

    assert compare_values(cpu["scf"], gpu["scf"], _ATOL_E, "SCF energy: cuEST vs CPU")
    assert compare_values(cpu["ss"], gpu["ss"], _ATOL_E, "MP2 SS: cuEST vs CPU")
    assert compare_values(cpu["os"], gpu["os"], _ATOL_E, "MP2 OS: cuEST vs CPU")
    assert compare_values(cpu["total"], gpu["total"], _ATOL_E, "MP2 total: cuEST vs CPU")
    assert compare_values(cpu["grad"], gpu["grad"], _ATOL_G, "MP2 gradient: cuEST vs CPU finite difference")
