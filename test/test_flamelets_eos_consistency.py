"""Validate CompressibleEOS.ensure_consistency_traceable (Stage 5, second
half) against ensure_consistency, the trusted Python-loop reference.

ensure_consistency's outer Gauss-Newton loop is a Python `for` loop with
an early `break` on convergence, calling evaluate_flamelet -> solve()
(Newton-then-BDF-fallback) each iteration -- none of that is traceable.
ensure_consistency_traceable replaces it with a bounded jax.lax.scan
(exactly config["eos"]["maxiter"] steps, converged-lanes frozen via
masking) over evaluate_flamelet_traceable -> _newton_loop_lax_steady
(Stage 4's bounded Newton loop, no BDF fallback). This must match the
Python version's final state/params/convergence classification before
any vmap batching is built on top of it.

Run with: pytest test_flamelets_eos_consistency.py --backend python
"""
from pathlib import Path
import cantera as ct
import jax.numpy as jnp
import numpy as np
import pytest
from pyrometheus.codegen.python import PythonCodeGenerator
from pyrometheus.flamelets.domain import Domain, DomainConfig
from pyrometheus.flamelets.make_pyro import make_pyro_object
from pyrometheus.flamelets.solver import FlameletSolver
from pyrometheus.flamelets.state import FlameletState
from pyrometheus.flamelets.thermodynamic_consistency import CompressibleEOS
from pyrometheus.flamelets.utils import bell_profile, stoichiometric_mixture_fraction

MECH = str(Path(__file__).parent / "mechs" / "sandiego.yaml")
FUEL = "H2"
TEMP_OX, TEMP_FU, PRESSURE = 500.0, 300.0, ct.one_atm
NUM_X = 101


def _config():
    return {
        "verbosity": False,
        "max_attempts": 10,
        "bdf": {
            "maxsteps": 10, "time_step": 1e-5,
            "newton": {"maxiter": 20, "tol": 1e-9},
        },
        "newton": {"maxiter": 30, "tol": 1e-8},
        "eos": {
            "maxiter": 10, "tol": 1e-8, "update_size": 0.4,
            "update_method": "gauss_newton",
        },
    }


@pytest.fixture(scope="module")
def rig():
    sol = ct.Solution(MECH)
    pyro_gas = make_pyro_object(PythonCodeGenerator.get_thermochem_class(sol), jnp)

    sol.TPX = TEMP_OX, PRESSURE, "O2:0.21, N2:0.79"
    y_ox = jnp.array(sol.Y)
    h_ox = float(sol.enthalpy_mass)

    sol.TPX = TEMP_FU, PRESSURE, f"{FUEL}:0.5, N2:0.5"
    y_fu = jnp.array(sol.Y)
    h_fu = float(sol.enthalpy_mass)

    z_st = float(stoichiometric_mixture_fraction(sol, y_ox, y_fu))
    domain = Domain(DomainConfig(num_x=NUM_X, x_l=0, x_r=1))
    solver = FlameletSolver(domain, pyro_gas, (y_ox, y_fu))
    z = jnp.array(domain.x)
    z_np = np.asarray(z)

    def diss_profile(chi_st):
        bval = 2 * domain.jac[0] ** 2
        p = chi_st * bell_profile(z) / bell_profile(z_st)
        return p.at[0].set(bval).at[-1].set(bval)

    # Baseline warm start: staged solve at chi=1000, the fixed physical
    # boundary conditions -- mirrors synthetic_data.py's FlameletModel /
    # fit_flame.py's get_baseline_guess pattern.
    config = _config()
    linear_h = h_ox + (h_fu - h_ox) * z_np
    linear_y = (
        np.asarray(y_ox)[:, None]
        + (np.asarray(y_fu) - np.asarray(y_ox))[:, None] * z_np[None, :]
    )
    equil_state = FlameletState(
        enthalpy=jnp.array(linear_h), mass_fractions=jnp.array(linear_y)
    )
    equil_temp = jnp.array(TEMP_OX + (TEMP_FU - TEMP_OX) * z_np)
    zero_visc = jnp.zeros(NUM_X)

    state_base, temp_base = solver.solve(
        False, config["newton"]["maxiter"], config["newton"]["tol"],
        config["bdf"]["newton"]["maxiter"], config["bdf"]["newton"]["tol"],
        config["bdf"]["time_step"], config["bdf"]["maxsteps"],
        False, config["max_attempts"],
        diss_profile(1000.0), zero_visc, equil_temp, PRESSURE, h_ox, h_fu,
        equil_state,
    )

    compressible_eos = CompressibleEOS(config, solver)
    return dict(
        solver=solver, compressible_eos=compressible_eos,
        state_base=state_base, temp_base=temp_base,
        pressure=PRESSURE, h_ox=h_ox, h_fu=h_fu,
        diss_profile=diss_profile, z=z, z_st=z_st,
    )


def _target_density_energy(rig, chi, z_index):
    """Forward-solve at the given chi (fixed baseline boundary
    conditions, per the plan's Stage 1 correction) and extract
    (density, energy) at one grid point -- the (density_sim, energy_sim)
    ensure_consistency is asked to match."""
    solver = rig["solver"]
    diss = rig["diss_profile"](chi)
    zero_visc = jnp.zeros(NUM_X)
    state, temp = solver.solve(
        False, 30, 1e-8, 20, 1e-9, 1e-5, 10, False, 10,
        diss, zero_visc, rig["temp_base"], rig["pressure"],
        rig["h_ox"], rig["h_fu"], rig["state_base"],
    )
    pyro_gas = solver.gov_eqns.pyro_gas
    density = pyro_gas.get_density(rig["pressure"], temp, state.mass_fractions)
    energy = pyro_gas.get_mixture_internal_energy_mass(temp, state.mass_fractions)
    return float(density[z_index]), float(energy[z_index]), diss


@pytest.mark.parametrize("chi,z_index", [
    (100.0, 30), (100.0, 70), (2000.0, 50), (4000.0, 26), (4000.0, 74),
])
def test_matches_python_ensure_consistency(rig, chi, z_index):
    ceos = rig["compressible_eos"]
    density_sim, energy_sim, diss = _target_density_energy(rig, chi, z_index)
    mix_frac_pdf = jnp.zeros(NUM_X).at[z_index].set(1)
    zero_visc = jnp.zeros(NUM_X)
    thermo_params = jnp.array([rig["pressure"], rig["h_ox"], rig["h_fu"]])

    (state_py, temp_py, params_py, it_py, delta_py, res_py, hist_py,
     _) = ceos.ensure_consistency(
        density_sim, energy_sim, thermo_params, mix_frac_pdf,
        diss, zero_visc, rig["temp_base"], rig["state_base"],
    )
    (state_lax, temp_lax, params_lax, it_lax, delta_lax, res_hist_lax,
     newton_ok_hist, converged_lax) = ceos.ensure_consistency_traceable(
        density_sim, energy_sim, thermo_params, mix_frac_pdf,
        diss, zero_visc, rig["temp_base"], rig["state_base"],
    )

    assert int(it_py) == int(it_lax), (
        f"chi={chi} z_index={z_index}: it mismatch py={int(it_py)} "
        f"lax={int(it_lax)}"
    )
    np.testing.assert_allclose(
        np.asarray(params_py), np.asarray(params_lax),
        rtol=1e-8, atol=1e-6,
        err_msg=f"chi={chi} z_index={z_index}: recovered params mismatch",
    )
    np.testing.assert_allclose(
        np.asarray(state_py.enthalpy), np.asarray(state_lax.enthalpy),
        rtol=1e-8, atol=1e-6,
    )


def test_traceable_always_bounded(rig):
    """Safety property: the traceable path always runs exactly
    config['eos']['maxiter'] internal scan steps (unlike the Python
    version's early break) -- confirm it terminates and 'it' stays in
    range regardless of input, across the same chi/z-index sweep."""
    ceos = rig["compressible_eos"]
    thermo_params = jnp.array([rig["pressure"], rig["h_ox"], rig["h_fu"]])
    zero_visc = jnp.zeros(NUM_X)
    maxiter = ceos.config["eos"]["maxiter"]
    for chi, z_index in [(100.0, 30), (4000.0, 26)]:
        density_sim, energy_sim, diss = _target_density_energy(rig, chi, z_index)
        mix_frac_pdf = jnp.zeros(NUM_X).at[z_index].set(1)
        _, _, _, it, _, _, _, _ = ceos.ensure_consistency_traceable(
            density_sim, energy_sim, thermo_params, mix_frac_pdf,
            diss, zero_visc, rig["temp_base"], rig["state_base"],
        )
        assert 0 <= int(it) <= maxiter - 1


def test_batch_matches_sequential(rig):
    """ensure_consistency_batch (jax.vmap over ensure_consistency_traceable)
    across a batch mixing nominal and hard-tier (near-extinction) points
    at different mixture fractions must match per-point sequential calls
    exactly -- the Stage 5 exit criterion for the full EOS-consistency
    pipeline, not just the inner Newton solve."""
    ceos = rig["compressible_eos"]
    thermo_params = jnp.array([rig["pressure"], rig["h_ox"], rig["h_fu"]])
    zero_visc = jnp.zeros(NUM_X)

    cases = [(100.0, 30), (100.0, 70), (4000.0, 26), (4000.0, 74)]
    batch = len(cases)

    density_list, energy_list, diss_list, pdf_list = [], [], [], []
    for chi, z_index in cases:
        d, e, diss = _target_density_energy(rig, chi, z_index)
        density_list.append(d)
        energy_list.append(e)
        diss_list.append(diss)
        pdf_list.append(jnp.zeros(NUM_X).at[z_index].set(1))

    density_batch = jnp.array(density_list)
    energy_batch = jnp.array(energy_list)
    diss_batch = jnp.stack(diss_list)
    pdf_batch = jnp.stack(pdf_list)
    visc_batch = jnp.tile(zero_visc[None], (batch, 1))
    temp_batch = jnp.tile(rig["temp_base"][None], (batch, 1))
    state_batch = FlameletState(
        enthalpy=jnp.tile(rig["state_base"].enthalpy[None], (batch, 1)),
        mass_fractions=jnp.tile(
            rig["state_base"].mass_fractions[None], (batch, 1, 1)
        ),
    )

    (state_v, temp_v, params_v, it_v, delta_v, res_hist_v,
     newton_ok_v, converged_v) = ceos.ensure_consistency_batch(
        density_batch, energy_batch, thermo_params, pdf_batch,
        diss_batch, visc_batch, temp_batch, state_batch,
    )

    for i, (chi, z_index) in enumerate(cases):
        (state_seq, temp_seq, params_seq, it_seq, _, _, _,
         converged_seq) = ceos.ensure_consistency_traceable(
            density_batch[i], energy_batch[i], thermo_params, pdf_batch[i],
            diss_batch[i], visc_batch[i], temp_batch[i], rig["state_base"],
        )
        assert int(it_v[i]) == int(it_seq), (
            f"chi={chi} z_index={z_index}: it mismatch"
        )
        assert bool(converged_v[i]) == bool(converged_seq)
        np.testing.assert_allclose(
            np.asarray(params_v[i]), np.asarray(params_seq),
            rtol=1e-8, atol=1e-6,
            err_msg=f"chi={chi} z_index={z_index}: batched params mismatch",
        )
        np.testing.assert_allclose(
            np.asarray(state_v.enthalpy[i]), np.asarray(state_seq.enthalpy),
            rtol=1e-8, atol=1e-6,
        )


@pytest.mark.parametrize("chi,z_index", [(100.0, 30), (2000.0, 50)])
def test_picard_traceable_matches_python(rig, chi, z_index):
    """The traceable Picard path must reproduce ensure_consistency's
    Python-loop Picard iterates, and its history must start at the
    initial params."""
    config = _config()
    config["eos"]["update_method"] = "picard"
    ceos = CompressibleEOS(config, rig["solver"])
    density_sim, energy_sim, diss = _target_density_energy(rig, chi, z_index)
    mix_frac_pdf = jnp.zeros(NUM_X).at[z_index].set(1)
    zero_visc = jnp.zeros(NUM_X)
    thermo_params = jnp.array([rig["pressure"], rig["h_ox"], rig["h_fu"]])

    (_, _, params_py, it_py, _, res_py, hist_py, _) = ceos.ensure_consistency(
        density_sim, energy_sim, thermo_params, mix_frac_pdf,
        diss, zero_visc, rig["temp_base"], rig["state_base"],
    )
    (_, _, params_lax, it_lax, _, res_lax, _, _,
     history) = ceos.ensure_consistency_traceable_history(
        density_sim, energy_sim, thermo_params, mix_frac_pdf,
        diss, zero_visc, rig["temp_base"], rig["state_base"],
    )

    assert int(it_py) == int(it_lax)
    np.testing.assert_allclose(
        np.asarray(params_py), np.asarray(params_lax), rtol=1e-8, atol=1e-6,
    )
    n = int(it_lax) + 1
    np.testing.assert_allclose(
        np.asarray(res_py[:n]), np.asarray(res_lax[:n]), rtol=1e-6, atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(hist_py[:n]),
        np.column_stack((history["enthalpy"], history["temperature"]))[:n],
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        np.asarray(history["params"][0]), np.asarray(thermo_params),
    )


# -- Adjoint gradients vs. central finite differences ---------------------
# eos_gradient is evaluated at the converged baseline with the converged
# temperature as the guess (the Gauss--Newton loop's iteration-0 call),
# which used to drop all R*T sensitivities (zero-iteration while_loop in
# the temperature inversion). The PDFs exercise the boundary trace: a
# delta next to each wall (the old one-sided trace was 50% off there), an
# interior delta, a broad interior PDF, and weights *on* the Dirichlet
# nodes (direct boundary dependence).

def _pdf_cases(z):
    z = np.asarray(z)
    broad = (z * (1.0 - z)) ** 2
    broad[[0, -1]] = 0.0
    trapezoid = np.full(z.size, 1.0 / (z.size - 1))
    trapezoid[[0, -1]] *= 0.5
    return {
        "delta_ox_wall": np.eye(z.size)[1],
        "delta_fu_wall": np.eye(z.size)[-2],
        "delta_interior": np.eye(z.size)[40],
        "broad_interior": broad / broad.sum(),
        "with_boundary_weights": trapezoid,
    }


@pytest.fixture(scope="module")
def filtered_fd(rig):
    solver = rig["solver"]
    pyro_gas = solver.gov_eqns.pyro_gas
    diss = rig["diss_profile"](1000.0)
    zero_visc = jnp.zeros(NUM_X)

    def fields(params):
        pressure, h_ox, h_fu = params
        state, temp = solver.solve(
            False, 30, 1e-9, 20, 1e-9, 1e-5, 10, False, 10,
            diss, zero_visc, rig["temp_base"], pressure, h_ox, h_fu,
            rig["state_base"],
        )
        y = state.mass_fractions
        return (np.asarray(pyro_gas.get_density(pressure, temp, y)),
                np.asarray(pyro_gas.get_mixture_internal_energy_mass(temp, y)))

    p, h_ox, h_fu = rig["pressure"], rig["h_ox"], rig["h_fu"]
    dp, dh = 1e-4 * p, 1e-4 * abs(h_ox)
    perturbed = {
        "p": [fields((p + s * dp, h_ox, h_fu)) for s in (1, -1)],
        "h": [fields((p, h_ox + s * dh, h_fu + s * dh)) for s in (1, -1)],
    }
    return perturbed, dict(p=dp, h=dh), diss


@pytest.mark.parametrize("pdf_name", [
    "delta_ox_wall", "delta_fu_wall", "delta_interior", "broad_interior",
    "with_boundary_weights",
])
def test_eos_gradient_matches_finite_differences(rig, filtered_fd, pdf_name):
    perturbed, steps, diss = filtered_fd
    w = _pdf_cases(rig["z"])[pdf_name]
    (g_rho, g_e), _ = rig["compressible_eos"].eos_gradient(
        rig["state_base"], jnp.array(w), diss, jnp.zeros(NUM_X),
        rig["temp_base"], rig["pressure"],
    )
    g_adj = np.array([np.asarray(g_rho), np.asarray(g_e)])  # [qoi, param]
    # Favre reconstruction: rho_hat = 1 / sum(w / rho), e_hat = sum w e
    # (manuscript Eqs. 6-7; gradient through the v_hat adjoint, Eqs. 15-21)
    g_fd = np.empty((2, 2))
    for j, key in enumerate(("p", "h")):
        (rho_p, e_p), (rho_m, e_m) = perturbed[key]
        g_fd[0, j] = (1.0 / (w @ (1.0 / rho_p)) - 1.0 / (w @ (1.0 / rho_m))
                      ) / (2 * steps[key])
        g_fd[1, j] = w @ (e_p - e_m) / (2 * steps[key])
    rel = np.linalg.norm(g_adj - g_fd, axis=1) / np.linalg.norm(g_fd, axis=1)
    assert np.all(rel < 1e-6), (pdf_name, rel, g_adj, g_fd)


# -- Favre (density-weighted) PDF: target recovery for a non-delta PDF ----
# The PDF weights are the density-weighted (Favre) PDF, so the reconstructed
# specific volume is v_hat = <R T / p> and rho_hat = 1 / v_hat; the residual
# is R = (rho_hat - rho_sim, e_hat - e_sim). The Picard pressure update
# p <- rho_sim <R T> has the fixed point rho_hat = rho_sim exactly.

@pytest.mark.parametrize(("method", "picard_gradient"), [
    ("picard", False), ("picard", True), ("gauss_newton", False)])
def test_recovers_target_parameters_broad_pdf(rig, method, picard_gradient):
    import copy
    solver = rig["solver"]
    pyro_gas = solver.gov_eqns.pyro_gas
    diss = rig["diss_profile"](1000.0)
    zero_visc = jnp.zeros(NUM_X)
    w = jnp.array(_pdf_cases(rig["z"])["broad_interior"])

    p_t = 1.5 * rig["pressure"]
    dh = 0.05 * abs(rig["h_ox"])
    params_t = np.array([p_t, rig["h_ox"] + dh, rig["h_fu"] + dh])
    state_t, temp_t = solver.solve(
        False, 30, 1e-9, 20, 1e-9, 1e-5, 10, False, 10,
        diss, zero_visc, rig["temp_base"], *params_t, rig["state_base"],
    )
    y = state_t.mass_fractions
    # Favre target: 1/rho_bar = sum w / rho (w is the density-weighted PDF)
    density_sim = 1.0 / jnp.sum(w / pyro_gas.get_density(p_t, temp_t, y))
    energy_sim = jnp.sum(
        w * pyro_gas.get_mixture_internal_energy_mass(temp_t, y)
    )

    config = copy.deepcopy(_config())
    config["eos"].update(update_method=method, update_size=1.0,
                         maxiter=40, tol=1e-12,
                         picard_gradient=picard_gradient)
    ceos = CompressibleEOS(config, solver)
    params0 = jnp.array([rig["pressure"], rig["h_ox"], rig["h_fu"]])
    (_, _, params, it, _, res, _, _) = ceos.ensure_consistency_traceable(
        density_sim, energy_sim, params0, w, diss, zero_visc,
        rig["temp_base"], rig["state_base"],
    )
    np.testing.assert_allclose(np.asarray(params), params_t, rtol=1e-6)


# -- Favre reconstruction, residual and Picard fixed point ------------------

@pytest.fixture(scope="module")
def favre_target(rig):
    """Target manifold (p x 1.5, h + 5%) under the broad interior PDF:
    Favre-filtered target density and energy."""
    solver = rig["solver"]
    pyro_gas = solver.gov_eqns.pyro_gas
    diss = rig["diss_profile"](1000.0)
    zero_visc = jnp.zeros(NUM_X)
    w = jnp.array(_pdf_cases(rig["z"])["broad_interior"])
    p_t = 1.5 * rig["pressure"]
    dh = 0.05 * abs(rig["h_ox"])
    params_t = jnp.array([p_t, rig["h_ox"] + dh, rig["h_fu"] + dh])
    state_t, temp_t = solver.solve(
        False, 30, 1e-9, 20, 1e-9, 1e-5, 10, False, 10,
        diss, zero_visc, rig["temp_base"], *params_t, rig["state_base"],
    )
    y = state_t.mass_fractions
    rho_t = pyro_gas.get_density(p_t, temp_t, y)
    e_t = pyro_gas.get_mixture_internal_energy_mass(temp_t, y)
    return dict(w=w, diss=diss, params_t=params_t, state_t=state_t,
                temp_t=temp_t, rho_t=rho_t, e_t=e_t,
                density_sim=1.0 / jnp.sum(w / rho_t),
                energy_sim=jnp.sum(w * e_t))


def test_reconstruction_is_favre(rig, favre_target):
    """evaluate_flamelet_traceable returns the Favre density
    rho_hat = 1 / <1/rho> = 1 / <R T / p> (Eq. 6) and e_hat = <e> (Eq. 7)."""
    ft = favre_target
    out = rig["compressible_eos"].evaluate_flamelet_traceable(
        ft["params_t"], ft["w"], ft["diss"], jnp.zeros(NUM_X),
        ft["temp_t"], ft["state_t"],
    )
    density, energy = out[2], out[3]
    np.testing.assert_allclose(float(density), float(ft["density_sim"]),
                               rtol=1e-10)
    np.testing.assert_allclose(float(energy), float(ft["energy_sim"]), rtol=1e-10)


@pytest.mark.parametrize("method", ["gauss_newton", "picard"])
def test_residual_is_favre_density(rig, favre_target, method):
    """The residual is R = (rho_hat - rho_sim, e_hat - e_sim), with the
    Favre rho_hat = 1 / <1/rho>, for both update methods, evaluated at the
    parameters entering the iteration."""
    import copy
    ft = favre_target
    config = copy.deepcopy(_config())
    config["eos"].update(update_method=method)
    ceos = CompressibleEOS(config, rig["solver"])
    fn = (ceos._gauss_newton_update_traceable if method == "gauss_newton"
          else ceos._picard_update_traceable)
    params_b = jnp.array([rig["pressure"], rig["h_ox"], rig["h_fu"]])
    _, temp_b, _, residual, _ = fn(
        ft["density_sim"], ft["energy_sim"], params_b, ft["w"], ft["diss"],
        jnp.zeros(NUM_X), rig["temp_base"], rig["state_base"],
    )
    pyro_gas = rig["solver"].gov_eqns.pyro_gas
    y = rig["state_base"].mass_fractions
    rho_b = pyro_gas.get_density(rig["pressure"], rig["temp_base"], y)
    e_b = pyro_gas.get_mixture_internal_energy_mass(rig["temp_base"], y)
    expected = np.array([
        float(1.0 / jnp.sum(ft["w"] / rho_b) - ft["density_sim"]),
        float(jnp.sum(ft["w"] * e_b) - ft["energy_sim"]),
    ])
    np.testing.assert_allclose(np.asarray(residual), expected, rtol=1e-6)


def test_picard_fixed_point_is_favre(rig, favre_target):
    """At the target parameters the Picard update vanishes: the pressure
    update p <- rho_sim <R T> has the fixed point rho_hat = rho_sim."""
    import copy
    ft = favre_target
    config = copy.deepcopy(_config())
    config["eos"].update(update_method="picard")
    ceos = CompressibleEOS(config, rig["solver"])
    _, _, update, _, _ = ceos._picard_update_traceable(
        ft["density_sim"], ft["energy_sim"], ft["params_t"], ft["w"],
        ft["diss"], jnp.zeros(NUM_X), ft["temp_t"], ft["state_t"],
    )
    update = np.asarray(update)
    assert abs(update[0]) < 1e-8 * float(ft["params_t"][0]), update
    assert np.all(np.abs(update[1:]) < 1e-8 * abs(rig["h_ox"])), update


# -- Temperature sensitivity: adjoint vs. finite differences ----------------
# temperature_gradient returns d T~/dk for the Favre-averaged temperature
# T~ = <T> = sum w T (for a delta PDF, the node temperature), w.r.t.
# (p, h) with h applied to both boundaries. Pressure acts on T only through
# the state (composition at fixed h), so (d e_hat/dk)/c_v is not dT/dk.

@pytest.fixture(scope="module")
def temperature_fd(rig):
    solver = rig["solver"]
    diss = rig["diss_profile"](1000.0)
    zero_visc = jnp.zeros(NUM_X)

    def temperature(params):
        pressure, h_ox, h_fu = params
        _, temp = solver.solve(
            False, 30, 1e-9, 20, 1e-9, 1e-5, 10, False, 10,
            diss, zero_visc, rig["temp_base"], pressure, h_ox, h_fu,
            rig["state_base"],
        )
        return np.asarray(temp)

    p, h_ox, h_fu = rig["pressure"], rig["h_ox"], rig["h_fu"]
    dp, dh = 1e-4 * p, 1e-4 * abs(h_ox)
    perturbed = {
        "p": [temperature((p + s * dp, h_ox, h_fu)) for s in (1, -1)],
        "h": [temperature((p, h_ox + s * dh, h_fu + s * dh)) for s in (1, -1)],
    }
    return perturbed, dict(p=dp, h=dh), diss


@pytest.mark.parametrize("pdf_name", [
    "delta_ox_wall", "delta_fu_wall", "delta_interior", "broad_interior",
    "with_boundary_weights",
])
def test_temperature_gradient_matches_finite_differences(rig, temperature_fd,
                                                         pdf_name):
    perturbed, steps, diss = temperature_fd
    w = _pdf_cases(rig["z"])[pdf_name]
    g_t, _ = rig["compressible_eos"].temperature_gradient(
        rig["state_base"], jnp.array(w), diss, jnp.zeros(NUM_X),
        rig["temp_base"], rig["pressure"],
    )
    g_fd = np.array([w @ (perturbed[k][0] - perturbed[k][1]) / (2 * steps[k])
                     for k in ("p", "h")])
    rel = np.linalg.norm(np.asarray(g_t) - g_fd) / np.linalg.norm(g_fd)
    assert rel < 1e-6, (pdf_name, rel, np.asarray(g_t), g_fd)


# -- Burning flamelet ---------------------------------------------------------
# The rig's baseline above never ignites (T < 450 K: pure mixing), so the
# source-term pressure sensitivity d(wdot)/dp vanishes there and the
# pressure components of the gradients are not exercised. This flamelet
# starts from the equilibrium guess (as scripts/demo.py does) and burns.

@pytest.fixture(scope="module")
def burning(rig):
    solver = rig["solver"]
    pyro_gas = solver.gov_eqns.pyro_gas
    sol = ct.Solution(MECH)
    z = np.asarray(rig["z"])
    sol.TPX = TEMP_OX, PRESSURE, "O2:0.21, N2:0.79"
    y_ox = sol.Y
    sol.TPX = TEMP_FU, PRESSURE, f"{FUEL}:0.5, N2:0.5"
    y_fu = sol.Y
    lin_h = rig["h_ox"] + (rig["h_fu"] - rig["h_ox"]) * z
    lin_y = y_ox[:, None] + (y_fu - y_ox)[:, None] * z[None, :]
    temp_eq = np.zeros(NUM_X)
    for i in range(NUM_X):
        sol.HPY = lin_h[i], PRESSURE, lin_y[:, i]
        sol.equilibrate("HP")
        temp_eq[i], lin_y[:, i] = sol.T, sol.Y
    diss = rig["diss_profile"](1000.0)
    zero_visc = jnp.zeros(NUM_X)

    def solve(params, state0, temp0):
        return solver.solve(
            False, 30, 1e-9, 20, 1e-9, 1e-5, 15, False, 10,
            diss, zero_visc, temp0, *params, state0,
        )

    params = (rig["pressure"], rig["h_ox"], rig["h_fu"])
    state, temp = solve(params, FlameletState(
        enthalpy=jnp.array(lin_h), mass_fractions=jnp.array(lin_y)),
        jnp.array(temp_eq))
    assert float(temp.max()) > 1500.0, "burning flamelet did not ignite"

    p, h_ox, h_fu = params
    dp, dh = 1e-4 * p, 1e-4 * abs(h_ox)
    perturbed = {}
    for key, plus, minus in (
            ("p", (p + dp, h_ox, h_fu), (p - dp, h_ox, h_fu)),
            ("h", (p, h_ox + dh, h_fu + dh), (p, h_ox - dh, h_fu - dh))):
        out = []
        for prm in (plus, minus):
            st, tp = solve(prm, state, temp)
            y = st.mass_fractions
            out.append(dict(
                temp=np.asarray(tp),
                rho=np.asarray(pyro_gas.get_density(prm[0], tp, y)),
                e=np.asarray(pyro_gas.get_mixture_internal_energy_mass(tp, y)),
            ))
        perturbed[key] = out
    return dict(state=state, temp=temp, diss=diss, pressure=p,
                perturbed=perturbed, steps=dict(p=dp, h=dh))


@pytest.mark.parametrize("pdf_name", ["delta_interior", "broad_interior",
                                      "delta_fu_wall"])
def test_gradients_burning_match_finite_differences(rig, burning, pdf_name):
    """Temperature, Favre density and energy gradients on the burning
    flamelet, where the pressure components carry the source-term
    sensitivity."""
    b = burning
    w = _pdf_cases(rig["z"])[pdf_name]
    ceos = rig["compressible_eos"]
    args = (b["state"], jnp.array(w), b["diss"], jnp.zeros(NUM_X), b["temp"],
            b["pressure"])
    g_t, _ = ceos.temperature_gradient(*args)
    (g_rho, g_e), _ = ceos.eos_gradient(*args)
    fd = {q: np.empty(2) for q in ("temp", "rho", "e")}
    for j, key in enumerate(("p", "h")):
        plus, minus = b["perturbed"][key]
        step = 2 * b["steps"][key]
        fd["temp"][j] = w @ (plus["temp"] - minus["temp"]) / step
        fd["e"][j] = w @ (plus["e"] - minus["e"]) / step
        fd["rho"][j] = (1.0 / (w @ (1.0 / plus["rho"]))
                        - 1.0 / (w @ (1.0 / minus["rho"]))) / step
    for name, g in (("temp", g_t), ("rho", g_rho), ("e", g_e)):
        g = np.asarray(g)
        # each component separately: the pressure one is the point here
        rel = np.abs(g - fd[name]) / np.abs(fd[name])
        assert np.all(rel < 1e-5), (pdf_name, name, g, fd[name])


def test_temperature_gradient_pressure_sign(rig, burning):
    """At the stoichiometric node of a burning flamelet, raising p raises
    T (faster chemistry at fixed h): dT/dp > 0, whereas
    (d e_hat/dp) / c_v < 0."""
    i = int(np.argmin(np.abs(np.asarray(rig["z"]) - rig["z_st"])))
    w = jnp.zeros(NUM_X).at[i].set(1.0)
    b = burning
    args = (b["state"], w, b["diss"], jnp.zeros(NUM_X), b["temp"],
            b["pressure"])
    g_t, _ = rig["compressible_eos"].temperature_gradient(*args)
    (_, g_e), _ = rig["compressible_eos"].eos_gradient(*args)
    assert float(g_t[0]) > 0.0 and float(g_e[0]) < 0.0, (g_t, g_e)


def test_temperature_gradient_batch_matches_single(rig):
    ceos = rig["compressible_eos"]
    diss = rig["diss_profile"](1000.0)
    cases = _pdf_cases(rig["z"])
    names = ["delta_interior", "broad_interior"]
    w = jnp.stack([jnp.array(cases[n]) for n in names])
    n = len(names)
    tile = lambda a: jnp.tile(a[None], (n,) + (1,) * a.ndim)  # noqa: E731
    state = FlameletState(enthalpy=tile(rig["state_base"].enthalpy),
                          mass_fractions=tile(rig["state_base"].mass_fractions))
    g_b, _ = ceos.temperature_gradient_batch(
        state, w, tile(diss), tile(jnp.zeros(NUM_X)), tile(rig["temp_base"]),
        jnp.full(n, rig["pressure"]),
    )
    for k in range(n):
        g_s, _ = ceos.temperature_gradient(
            rig["state_base"], w[k], diss, jnp.zeros(NUM_X), rig["temp_base"],
            rig["pressure"],
        )
        np.testing.assert_allclose(np.asarray(g_b[k]), np.asarray(g_s),
                                   rtol=1e-12)
