r"""Compressible-EOS consistency layer on top of the flamelet solver.

In a compressible LES/RANS code, the filtered density and energy of a
non-premixed reacting flow are typically tabulated as moments of the
flamelet state against a presumed mixture-fraction PDF.  This module
recovers the flamelet boundary parameters ``(pressure, h_ox, h_fu)``
that make those filtered quantities consistent with a target
``(density_sim, energy_sim)`` provided by the host solver.

The mixture-fraction PDF is density-weighted (Favre): the quadrature
weights ``w`` (PDF * dZ) average specific quantities, so the
reconstructed specific volume and internal energy are

.. math::

    \hat{v} = \sum w \, R T / p = 1 / \hat{\rho}, \qquad
    \hat{e} = \sum w \, (h - R T),

The consistency residual is ``R = (rho_hat - density_sim, e_hat -
energy_sim)`` with the Favre density ``rho_hat = 1 / v_hat``; its
gradient follows from the adjoint of ``v_hat`` as
``d rho_hat = -rho_hat**2 d v_hat``.  (A residual in ``v_hat`` has the
same root, but ``v_hat = <R T> / p`` is hyperbolic in ``p``, which costs
Gauss--Newton about two extra iterations for a two-fold compression.)

The :class:`CompressibleEOS` class drives the search with either a
Gauss--Newton update (using density- *and* energy-gradient information
from adjoint solves) or a Picard update (using enthalpy gradients
only).  Sensitivities are computed by solving the adjoint of the
flamelet operator returned by
:meth:`FlameletEquations.adjoint_operator`.
"""

import time
import jax
import numpy as np
import jax.numpy as jnp
from typing import Dict
from functools import partial
from pyrometheus.flamelets.solver import FlameletSolver
from pyrometheus.flamelets.state import (
    FlameletState, _state_to_array, _array_to_state
)
from pyrometheus.flamelets.linear_solver import block_thomas


class CompressibleEOS:
    """Driver that enforces compressible-EOS consistency on a flamelet table.

    Parameters
    ----------
    config : dict
        Nested configuration dictionary supplying tolerances,
        iteration counts and step sizes for the inner Newton, BDF and
        outer EOS-consistency loops; see :meth:`ensure_consistency`
        for the schema used.
    forward_solver : FlameletSolver
        Pre-built flamelet solver supplying the residual, adjoint
        operator and compressible-EOS helpers.

    Attributes
    ----------
    config : dict
        Mutable copy of the user-provided configuration.
    fwd_solver : FlameletSolver
        The wrapped flamelet solver.
    unit_h : jnp.ndarray
        ``(num_vars, num_x)`` selector for the enthalpy component of
        the state, used to build the right-hand side of the adjoint
        problem.
    """

    def __init__(self,
                 config: Dict,
                 forward_solver: FlameletSolver,):
        self.config = config
        self.fwd_solver = forward_solver

        num_v = self.fwd_solver.gov_eqns.pyro_gas.num_species + 1
        num_x = self.fwd_solver.gov_eqns.laplacian.domain.num_x
        self.unit_h = jnp.zeros((num_v, num_x))
        self.unit_h = self.unit_h.at[0].set(jnp.ones(num_x))

    def update_config_option(self, option_path: str, option_val):
        """Set ``config[path][to][option] = option_val``.

        ``option_path`` uses ``"/"`` as a separator.  Intermediate
        levels that do not yet exist are created as empty dictionaries.

        Raises
        ------
        TypeError
            If an intermediate path segment exists but is not a dict.
        """

        keys = option_path.split("/")

        current = self.config
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            if not isinstance(current[k], dict):
                raise TypeError(f"Path segment {k} is not a dict")
            current = current[k]

        current[keys[-1]] = option_val

    def _residual_scale(self):
        """Constant residual scales ``(rho_ref, e_ref)`` from
        ``config["eos"]["residual_scale"]`` (default ``(1, 1)``, the raw
        dimensional residual). The scaled residual is
        ``((rho_hat - density_sim) / rho_ref, (e_hat - energy_sim) / e_ref)``.
        For a square, nonsingular 2x2 Jacobian the Gauss--Newton step does
        not depend on these scales; they set the reported residual norm."""
        s = self.config["eos"].get("residual_scale")
        return jnp.ones(2) if s is None else jnp.asarray(s, dtype=jnp.float64)

    def _param_scale(self):
        """Constant parameter scales ``(p_ref, h_ref)`` from
        ``config["eos"]["param_scale"]`` (default ``(1, 1)``). The stopping
        test is ``|| (dp / p_ref, dh_ox / h_ref) ||_2 < config["eos"]["tol"]``:
        only the two independent updates enter (``h_fu`` mirrors ``h_ox``)."""
        s = self.config["eos"].get("param_scale")
        return jnp.ones(2) if s is None else jnp.asarray(s, dtype=jnp.float64)

    def _step_norm(self, update):
        """Scaled norm of the independent update ``(dp, dh_ox)``."""
        return jnp.linalg.norm(update[:2] / self._param_scale())

    def _scaled_residual(self, residual):
        return residual / self._residual_scale()

    def _solve_adjoint(self, adj_ops, adj_rhs):
        """Solve the discrete adjoint and return the boundary-enthalpy traces.

        ``adj_rhs`` is ``-dJ/dphi`` (shape ``(num_v, num_x)``) for a
        PDF-weighted functional ``J``. The flamelet residual has identity
        Dirichlet rows ``phi_0 - phi_bc`` while the interior rows couple to
        ``phi_0`` through the Laplacian stencil ``1/dZ**2``; the adjoint
        operator from :meth:`FlameletEquations.adjoint_operator` reuses the
        Laplacian's (non-transposed) boundary rows, which equals the exact
        transpose only for a right-hand side vanishing on the Dirichlet
        rows. We therefore solve with those rows zeroed, which yields the
        exact interior adjoint ``lambda``, and the exact discrete
        sensitivities are

        .. math::

            dJ/dh_{ox} = \\lambda_{h,1} / \\Delta Z^2 + \\partial J/\\partial h_0,
            \\qquad
            dJ/dh_{fu} = \\lambda_{h,N-2} / \\Delta Z^2
            + \\partial J/\\partial h_{N-1},

        the second terms being the direct dependence of the boundary
        nodes (``-adj_rhs`` there; zero for interior-only PDF weights).

        Returns
        -------
        tuple
            ``(adjoint_as_array, h_gradient_ox, h_gradient_fu)``.
        """
        dx = self.fwd_solver.gov_eqns.laplacian.domain.dx
        direct_ox = -adj_rhs[0, 0]
        direct_fu = -adj_rhs[0, -1]
        adj_rhs = adj_rhs.at[:, 0].set(0.0).at[:, -1].set(0.0)
        adjoint_as_array = block_thomas(*adj_ops, adj_rhs.T).T
        h_gradient_ox = adjoint_as_array[0, 1] / dx**2 + direct_ox
        h_gradient_fu = adjoint_as_array[0, -2] / dx**2 + direct_fu
        return adjoint_as_array, h_gradient_ox, h_gradient_fu

    @partial(jax.jit, static_argnums=0)
    def enthalpy_gradient(self,
                          state: FlameletState,
                          mixture_fraction_pdf: jnp.ndarray,
                          diss_rate: jnp.ndarray,
                          viscous_diss: jnp.ndarray,
                          temp_guess: jnp.ndarray,
                          pressure: jnp.float64):
        """Adjoint-based enthalpy gradient w.r.t. h_ox, h_fu

        Solves the adjoint equation with right-hand side
        ``-unit_h * mixture_fraction_pdf`` and contracts the boundary
        traces of the adjoint state into the gradient of
        ``<h>`` (the PDF average of ``h``) with respect to the
        oxidizer- and fuel-side boundary enthalpies.  The two
        contributions are combined into a single scalar gradient.

        Returns
        -------
        tuple
            ``(rt, adjoint_state_h, h_gradient)`` where ``rt`` is the
            point-wise ``R T``, ``adjoint_state_h`` is the adjoint
            field, and ``h_gradient`` is the combined boundary-enthalpy
            sensitivity.
        """

        # Get state as array
        state_as_array = _state_to_array(state)
        # Set up the problem
        rt = self.fwd_solver.gov_eqns.compressible_eos_rt(
            state_as_array,
            temp_guess,
            pressure
        )

        adj_op_lower, adj_op_central, adj_op_upper = (
            self.fwd_solver.gov_eqns.adjoint_operator(
                state,
                diss_rate,
                viscous_diss,
                temp_guess,
                pressure
            )
        )

        # Adjoint solve for enthalpy
        adj_rhs = -self.unit_h * mixture_fraction_pdf
        adjoint_h_as_array, h_gradient_ox, h_gradient_fu = (
            self._solve_adjoint(
                (adj_op_lower, adj_op_central, adj_op_upper), adj_rhs
            )
        )
        adjoint_state_h = _array_to_state(adjoint_h_as_array)
        h_gradient = h_gradient_ox + h_gradient_fu
        return rt, adjoint_state_h, h_gradient

    @partial(jax.jit, static_argnums=0)
    def eos_gradient(self,
                     state: FlameletState,
                     mixture_fraction_pdf: jnp.ndarray,
                     diss_rate: jnp.ndarray,
                     viscous_diss: jnp.ndarray,
                     temp_guess: jnp.ndarray,
                     pressure: jnp.float64):
        """Adjoint gradient of the Favre-averaged density and internal
        energy.

        Solves two adjoint problems sharing the same operator: one
        whose right-hand side is the specific-volume sensitivity
        :math:`-(1 / p)\\, \\nabla_{\\phi} (R T)`, and one whose
        right-hand side carries both the direct sensitivity of the
        internal energy to ``h`` and the indirect contribution through
        ``R T``.  The boundary traces of each adjoint state are
        combined with the source-term sensitivity with respect to
        pressure (also vmap/jacfwd'd in
        :class:`FlameletEquations`) and integrated over the
        mixture-fraction PDF quadrature weights (the same plain weighted
        sum used for the filtered values in :meth:`evaluate_flamelet`)
        to produce the ``(p, h)`` gradients of the filtered specific
        volume ``v_hat = <R T / p>`` and energy ``e_hat = <h - R T>``.
        The density gradient is ``d rho_hat = -rho_hat**2 d v_hat``, with
        the Favre density ``rho_hat = 1 / v_hat``.

        Returns
        -------
        tuple
            ``((density_gradient, energy_gradient),
            (adjoint_state_v, adjoint_state_e))``.  Each gradient is a
            length-2 array ``(d/dp, d/dh_boundary)`` (with the latter
            applied symmetrically to both boundary enthalpies in the
            outer iteration).
        """
        # Get state as array
        state_as_array = _state_to_array(state)
        # Set up the problem
        rt = self.fwd_solver.gov_eqns.compressible_eos_rt(
            state_as_array,
            temp_guess,
            pressure
        )
        rt_jacobian = self.fwd_solver.gov_eqns.compressible_eos_rt_jacobian(
            state_as_array,
            temp_guess,
            pressure
        )

        adj_op_lower, adj_op_central, adj_op_upper = (
            self.fwd_solver.gov_eqns.adjoint_operator(
                state,
                diss_rate,
                viscous_diss,
                temp_guess,
                pressure
            )
        )

        ds_dp = self.fwd_solver.gov_eqns.source_gradient_wrt_pressure(
            state_as_array,
            viscous_diss,
            temp_guess,
            pressure
        ) / (0.5 * diss_rate[:, None])
        # The flamelet residual masks the source term on the Dirichlet
        # rows (see FlameletEquations.rhs), so dR/dp vanishes there.
        ds_dp = ds_dp.at[0].set(0.0).at[-1].set(0.0)

        # Specific volume v = R T / p: adjoint rhs -dv/dphi (Eq. 17), and
        # the explicit pressure dependence dv/dp = -R T / p^2 (Eq. 15)
        adj_rhs = -(1.0 / pressure) * rt_jacobian.T * mixture_fraction_pdf
        adjoint_v_as_array, volume_gradient_ox, volume_gradient_fu = (
            self._solve_adjoint(
                (adj_op_lower, adj_op_central, adj_op_upper), adj_rhs
            )
        )
        adjoint_state_v = _array_to_state(adjoint_v_as_array)
        integrand = -(rt / pressure**2) * mixture_fraction_pdf + jnp.einsum(
            "ij,ji->i",
            ds_dp,
            adjoint_v_as_array,
        )

        # Notes on the following:
        # Adjoint state already includes a dZ factor implicitly
        # So it is not included in the quadrature, and has to be
        # divided out _twice_ in the derivative.
        # ``mixture_fraction_pdf`` holds quadrature weights (PDF * dZ),
        # and the reconstructed volume/energy are plain weighted sums
        # (see evaluate_flamelet), so the gradient uses the same sum.
        volume_gradient_p = jnp.sum(integrand)
        volume_gradient = jnp.stack((
            volume_gradient_p,
            volume_gradient_ox + volume_gradient_fu
        ))
        # Favre density rho_hat = 1 / v_hat
        density = 1.0 / jnp.sum((rt / pressure) * mixture_fraction_pdf)
        density_gradient = -density**2 * volume_gradient

        # Internal energy
        adj_rhs = -(
            self.unit_h
            - rt_jacobian.T
        ) * mixture_fraction_pdf
        adjoint_e_as_array, energy_gradient_ox, energy_gradient_fu = (
            self._solve_adjoint(
                (adj_op_lower, adj_op_central, adj_op_upper), adj_rhs
            )
        )
        adjoint_state_e = _array_to_state(adjoint_e_as_array)

        integrand = jnp.einsum(
            "ij,ji->i",
            ds_dp,
            adjoint_e_as_array
        )
        energy_gradient_p = jnp.sum(integrand)
        energy_gradient = jnp.stack((
            energy_gradient_p,
            energy_gradient_ox + energy_gradient_fu
        ))

        return (
            (density_gradient, energy_gradient),
            (adjoint_state_v, adjoint_state_e)
        )

    @partial(jax.jit, static_argnums=0)
    def eos_gradient_batch(self,
                           state: FlameletState,
                           mixture_fraction_pdf: jnp.ndarray,
                           diss_rate: jnp.ndarray,
                           viscous_diss: jnp.ndarray,
                           temp_guess: jnp.ndarray,
                           pressure: jnp.ndarray):
        """Batched twin of :meth:`eos_gradient` via ``jax.vmap``. Used as
        the post-hoc gradient evaluation at each point's final converged
        ``(state, pressure)`` from :meth:`ensure_consistency_batch` --
        that method itself does not return a final-state gradient (only
        the per-iteration gradients used internally to drive the
        Gauss-Newton search, at each iteration's pre-update params).

        Every argument is batched along its leading axis (matching
        ``ensure_consistency_batch``'s per-point outputs), including
        ``pressure`` (unlike the other batched entry points in this
        module, where boundary conditions are shared/closed-over --
        here each point has its own *recovered* pressure from the EOS
        search, so it must be batched too).

        Returns
        -------
        tuple
            ``((density_gradient, energy_gradient), (adjoint_state_v,
            adjoint_state_e))``, each batched along its leading axis --
            same shape as :meth:`eos_gradient`'s single-point return.
        """
        return jax.vmap(
            self.eos_gradient,
            in_axes=(0, 0, 0, 0, 0, 0),
        )(
            state, mixture_fraction_pdf, diss_rate, viscous_diss,
            temp_guess, pressure,
        )

    @partial(jax.jit, static_argnums=0)
    def temperature_gradient(self,
                             state: FlameletState,
                             mixture_fraction_pdf: jnp.ndarray,
                             diss_rate: jnp.ndarray,
                             viscous_diss: jnp.ndarray,
                             temp_guess: jnp.ndarray,
                             pressure: jnp.float64):
        """Adjoint gradient of the Favre-averaged temperature
        ``T~ = <T>`` (for a delta PDF, the node temperature) with respect
        to ``(p, h)``.

        The adjoint right-hand side is ``-w dT/dphi`` with ``T = T(h, Y)``
        recovered implicitly; ``T`` has no explicit pressure dependence,
        so ``dT~/dp`` is the source-term contraction with the adjoint
        alone, as for the energy in :meth:`eos_gradient`.  Note that
        ``(d e_hat/dk) / c_v`` is not ``dT~/dk``: at fixed ``h``, pressure
        changes ``T`` through the composition.

        Returns
        -------
        tuple
            ``(temperature_gradient, adjoint_state)``; the gradient is a
            length-2 array ``(d/dp, d/dh_boundary)`` (the latter applied
            to both boundary enthalpies).
        """
        state_as_array = _state_to_array(state)
        temp_jacobian = self.fwd_solver.gov_eqns.temperature_jacobian(
            state_as_array,
            temp_guess,
            pressure
        )
        adj_ops = self.fwd_solver.gov_eqns.adjoint_operator(
            state,
            diss_rate,
            viscous_diss,
            temp_guess,
            pressure
        )
        ds_dp = self.fwd_solver.gov_eqns.source_gradient_wrt_pressure(
            state_as_array,
            viscous_diss,
            temp_guess,
            pressure
        ) / (0.5 * diss_rate[:, None])
        # Masked on the Dirichlet rows, as in eos_gradient
        ds_dp = ds_dp.at[0].set(0.0).at[-1].set(0.0)

        adj_rhs = -temp_jacobian.T * mixture_fraction_pdf
        adjoint_as_array, gradient_ox, gradient_fu = self._solve_adjoint(
            adj_ops, adj_rhs
        )
        gradient_p = jnp.sum(jnp.einsum("ij,ji->i", ds_dp, adjoint_as_array))
        return (
            jnp.stack((gradient_p, gradient_ox + gradient_fu)),
            _array_to_state(adjoint_as_array),
        )

    @partial(jax.jit, static_argnums=0)
    def temperature_gradient_batch(self,
                                   state: FlameletState,
                                   mixture_fraction_pdf: jnp.ndarray,
                                   diss_rate: jnp.ndarray,
                                   viscous_diss: jnp.ndarray,
                                   temp_guess: jnp.ndarray,
                                   pressure: jnp.ndarray):
        """Batched twin of :meth:`temperature_gradient` via ``jax.vmap``;
        every argument is batched along its leading axis, as in
        :meth:`eos_gradient_batch`."""
        return jax.vmap(
            self.temperature_gradient,
            in_axes=(0, 0, 0, 0, 0, 0),
        )(
            state, mixture_fraction_pdf, diss_rate, viscous_diss,
            temp_guess, pressure,
        )

    def evaluate_flamelet(self,
                          params: jnp.ndarray,
                          mixture_fraction_pdf,
                          diss_rate: jnp.ndarray,
                          viscous_diss: jnp.ndarray,
                          temp_guess: jnp.ndarray,
                          state_guess: FlameletState):
        """Solve flamelet to compute ``(rho_hat, e_hat)`` and their gradients.

        Used as the inner kernel of the Gauss--Newton update: it
        produces the Favre-averaged density ``1 / <R T / p>`` and energy
        along with their adjoint-based gradients with respect to
        ``(p, h)``.

        Parameters
        ----------
        params : jnp.ndarray
            Length-3 array ``(pressure, h_ox, h_fu)``.
        mixture_fraction_pdf : jnp.ndarray
            Presumed density-weighted (Favre) mixture-fraction PDF
            times dZ, used as the quadrature weight.
        diss_rate, viscous_diss, temp_guess
            See :meth:`FlameletEquations.rhs`.
        state_guess : FlameletState
            Initial guess for the inner flamelet solve.

        Returns
        -------
        tuple
            ``(state, temperature, density, energy, density_gradient,
            energy_gradient)``.
        """
        pressure, h_ox, h_fu = params
        t_solve = time.time()
        state, temp = self.fwd_solver.solve(
            self.config["verbosity"],
            self.config["newton"]["maxiter"],
            self.config["newton"]["tol"],
            self.config["bdf"]["newton"]["maxiter"],
            self.config["bdf"]["newton"]["tol"],
            self.config["bdf"]["time_step"],
            self.config["bdf"]["maxsteps"],
            True,
            self.config["max_attempts"],
            diss_rate,
            viscous_diss,
            temp_guess,
            pressure,
            h_ox,
            h_fu,
            state_guess
        )
        state.enthalpy.block_until_ready()
        if self.config["verbosity"]:
            print(f"solve time: {(time.time() - t_solve):.4e} s")

        t_adj = time.time()
        (density_gradient, energy_gradient), (adj_v, adj_e) = (
            self.eos_gradient(
                state,
                mixture_fraction_pdf,
                diss_rate,
                viscous_diss,
                temp_guess,
                pressure,
            )
        )
        adj_v.enthalpy.block_until_ready()
        if self.config["verbosity"]:
            print(f"adjoint time: {(time.time() - t_adj):.4e} s")

        rt = self.fwd_solver.gov_eqns.compressible_eos_rt(
            _state_to_array(state),
            temp,
            pressure
        )
        density = 1.0 / jnp.sum(
            (rt / pressure) * mixture_fraction_pdf
        )
        energy = jnp.sum(
            (state.enthalpy - rt) * mixture_fraction_pdf
        )
        return (
            state,
            temp,
            density,
            energy,
            density_gradient,
            energy_gradient
        )

    def _gauss_newton_update(self,
                             density_sim: jnp.float64,
                             energy_sim: jnp.float64,
                             params: jnp.ndarray,
                             mixture_fraction_pdf: jnp.ndarray,
                             diss_rate: jnp.ndarray,
                             viscous_diss: jnp.ndarray,
                             temp_guess: jnp.ndarray,
                             state_guess: FlameletState):
        """Single Gauss--Newton update for ``(pressure, h_boundary)``.

        Uses :meth:`evaluate_flamelet` to gather the residual
        ``(rho_hat - density_sim, e_hat - energy_sim)`` (Favre
        ``rho_hat``) and its 2x2 Jacobian, then solves
        the normal equations.  The single boundary-enthalpy update
        is mirrored to both ``h_ox`` and ``h_fu`` to preserve a fixed
        ``h_ox - h_fu``.

        Returns
        -------
        tuple
            ``(state, temperature, update, residual)`` where
            ``update`` is the length-3 search direction to be applied
            to ``params`` and ``residual`` is the length-2 mismatch
            vector.
        """

        state, temp, density, energy, d_grad, e_grad = self.evaluate_flamelet(
            params,
            mixture_fraction_pdf,
            diss_rate,
            viscous_diss,
            temp_guess,
            state_guess
        )
        grad_matrix = jnp.stack((
            d_grad,
            e_grad
        ))
        residual = jnp.stack((
            density - density_sim,
            energy - energy_sim
        ))

        rs = self._residual_scale()
        gs = grad_matrix / rs[:, None]
        v = jnp.linalg.solve(
            gs.T @ gs,
            -gs.T @ (residual / rs)
        )
        update = jnp.array([v[0], v[1], v[1]])
        return state, temp, update, residual

    def _steady_newton_fn(self, state, diss_rate, viscous_diss, temp_guess,
                          pressure, h_ox, h_fu):
        return _state_to_array(
            self.fwd_solver.gov_eqns.rhs(
                state, diss_rate, viscous_diss, temp_guess,
                pressure, h_ox, h_fu
            )
        )

    def _steady_newton_jac(self, state, diss_rate, viscous_diss, temp_guess,
                           pressure, h_ox, h_fu):
        return self.fwd_solver.gov_eqns.jac(
            state, diss_rate, viscous_diss, temp_guess, pressure
        )

    def evaluate_flamelet_traceable(self,
                                    params: jnp.ndarray,
                                    mixture_fraction_pdf,
                                    diss_rate: jnp.ndarray,
                                    viscous_diss: jnp.ndarray,
                                    temp_guess: jnp.ndarray,
                                    state_guess: FlameletState):
        """Traceable (bounded, no BDF fallback) twin of
        :meth:`evaluate_flamelet`, for use inside a ``jax.lax.scan``/
        ``jax.vmap`` batch.

        :meth:`evaluate_flamelet` calls :meth:`FlameletSolver.solve`,
        whose Python-level Newton-then-BDF-fallback orchestration can't
        be traced (data-dependent early return on a JAX array's runtime
        value). This uses :meth:`FlameletSolver._newton_loop_lax_steady`
        (the bounded, divergence-aware lax loop) instead -- the "vmap the
        pure-Newton (fast) path" strategy from the plan's Stage 4
        contingency tier 2. Points whose Newton attempt fails (returned
        ``success=False``) are NOT retried via BDF here; the caller is
        responsible for gathering those and re-solving via the existing
        :meth:`evaluate_flamelet`/:meth:`FlameletSolver.solve` path.

        Returns
        -------
        tuple
            ``(state, temperature, density, energy, density_gradient,
            energy_gradient, newton_success)`` -- same as
            :meth:`evaluate_flamelet` plus the Newton success flag.
        """
        pressure, h_ox, h_fu = params
        state, it, delta, newton_success = self.fwd_solver._newton_loop_lax_steady(
            self._steady_newton_fn,
            self._steady_newton_jac,
            state_guess,
            self.config["newton"]["maxiter"],
            self.config["newton"]["tol"],
            diss_rate,
            viscous_diss,
            temp_guess,
            pressure,
            h_ox,
            h_fu,
        )
        temp = self.fwd_solver.gov_eqns.pyro_gas.get_temperature_from_enthalpy(
            state.enthalpy, state.mass_fractions, temp_guess
        )

        (density_gradient, energy_gradient), (adj_v, adj_e) = (
            self.eos_gradient(
                state,
                mixture_fraction_pdf,
                diss_rate,
                viscous_diss,
                temp_guess,
                pressure,
            )
        )

        rt = self.fwd_solver.gov_eqns.compressible_eos_rt(
            _state_to_array(state),
            temp,
            pressure
        )
        density = 1.0 / jnp.sum(
            (rt / pressure) * mixture_fraction_pdf
        )
        energy = jnp.sum(
            (state.enthalpy - rt) * mixture_fraction_pdf
        )
        return (
            state,
            temp,
            density,
            energy,
            density_gradient,
            energy_gradient,
            newton_success,
        )

    def _gauss_newton_update_traceable(self,
                                       density_sim: jnp.float64,
                                       energy_sim: jnp.float64,
                                       params: jnp.ndarray,
                                       mixture_fraction_pdf: jnp.ndarray,
                                       diss_rate: jnp.ndarray,
                                       viscous_diss: jnp.ndarray,
                                       temp_guess: jnp.ndarray,
                                       state_guess: FlameletState):
        """Traceable twin of :meth:`_gauss_newton_update`, built on
        :meth:`evaluate_flamelet_traceable`. See that method's docstring
        for what's different (no BDF fallback).

        Returns
        -------
        tuple
            ``(state, temperature, update, residual, newton_success)``.
        """
        (state, temp, density, energy, d_grad, e_grad,
         newton_success) = self.evaluate_flamelet_traceable(
            params,
            mixture_fraction_pdf,
            diss_rate,
            viscous_diss,
            temp_guess,
            state_guess
        )
        grad_matrix = jnp.stack((
            d_grad,
            e_grad
        ))
        residual = jnp.stack((
            density - density_sim,
            energy - energy_sim
        ))

        rs = self._residual_scale()
        gs = grad_matrix / rs[:, None]
        v = jnp.linalg.solve(
            gs.T @ gs,
            -gs.T @ (residual / rs)
        )
        update = jnp.array([v[0], v[1], v[1]])
        return state, temp, update, residual, newton_success

    def _picard_sensitivity(self,
                            state: FlameletState,
                            mixture_fraction_pdf: jnp.ndarray,
                            diss_rate: jnp.ndarray,
                            viscous_diss: jnp.ndarray,
                            temp_guess: jnp.ndarray,
                            pressure: jnp.float64):
        """Point-wise ``R T`` and the enthalpy sensitivity of a Picard update.

        Gradient-free by default: the sensitivity of the PDF-averaged
        internal energy to the boundary enthalpies is taken as one
        (``Delta k = -R``).  If ``config["eos"]["picard_gradient"]`` is
        ``True``, it is the adjoint gradient of ``<h>`` from
        :meth:`enthalpy_gradient` instead (one extra adjoint solve per
        iteration).

        Returns
        -------
        tuple
            ``(rt, dh_dk)``.
        """
        if self.config["eos"].get("picard_gradient", False):
            rt, _, dh_dk = self.enthalpy_gradient(
                state,
                mixture_fraction_pdf,
                diss_rate,
                viscous_diss,
                temp_guess,
                pressure
            )
            return rt, dh_dk

        rt = self.fwd_solver.gov_eqns.compressible_eos_rt(
            _state_to_array(state),
            temp_guess,
            pressure
        )
        return rt, 1.0

    def _picard_update(self,
                       density_sim: jnp.float64,
                       energy_sim: jnp.float64,
                       params: jnp.ndarray,
                       mixture_fraction_pdf: jnp.ndarray,
                       diss_rate: jnp.ndarray,
                       viscous_diss: jnp.ndarray,
                       temp_guess: jnp.ndarray,
                       state_guess: FlameletState):
        """Single Picard-style update for ``(pressure, h_boundary)``.

        Decouples the two updates: ``pressure`` is updated by the
        ideal-gas relation ``p = density_sim <R T>`` under the Favre PDF,
        whose fixed point is ``rho_hat = p / <R T> = density_sim``
        exactly, and the boundary enthalpy is shifted by the
        internal-energy residual.  By default the update is gradient-free (unit
        sensitivity, no adjoint solve); with
        ``config["eos"]["picard_gradient"] = True`` the residual is
        scaled by the enthalpy-only adjoint gradient (see
        :meth:`_picard_sensitivity`).  Cheaper per iteration than
        :meth:`_gauss_newton_update`, but converges more slowly.

        Returns
        -------
        tuple
            ``(state, temperature, update, residual)``.
        """

        pressure, h_ox, h_fu = params
        t_solve = time.time()
        state, temp = self.fwd_solver.solve(
            self.config["verbosity"],
            self.config["newton"]["maxiter"],
            self.config["newton"]["tol"],
            self.config["bdf"]["newton"]["maxiter"],
            self.config["bdf"]["newton"]["tol"],
            self.config["bdf"]["time_step"],
            self.config["bdf"]["maxsteps"],
            True,
            self.config["max_attempts"],
            diss_rate,
            viscous_diss,
            temp_guess,
            pressure,
            h_ox,
            h_fu,
            state_guess
        )
        state.enthalpy.block_until_ready()
        if self.config["verbosity"]:
            print(f"solve time: {(time.time() - t_solve):.4e} s")

        rt, dh_dk = self._picard_sensitivity(
            state,
            mixture_fraction_pdf,
            diss_rate,
            viscous_diss,
            temp_guess,
            pressure
        )
        density = 1.0 / jnp.sum(
            (rt / pressure) * mixture_fraction_pdf
        )
        energy = jnp.sum(
            (state.enthalpy - rt) * mixture_fraction_pdf
        )
        # Ideal-gas p-update under the Favre PDF: p = rho_sim <R T>, i.e.
        # p_new = p rho_sim / rho_hat, whose fixed point is rho_hat = rho_sim.
        dp = density_sim * jnp.sum(
            mixture_fraction_pdf * rt
        ) - pressure
        dh = (energy_sim - energy) / dh_dk

        update = jnp.array([
            dp,
            dh,
            dh  # Assumes fixed \Delta h = h_ox - h_fu
        ])
        residual = jnp.array([
            density - density_sim,
            energy - energy_sim
        ])
        return state, temp, update, residual

    def _picard_update_traceable(self,
                                 density_sim: jnp.float64,
                                 energy_sim: jnp.float64,
                                 params: jnp.ndarray,
                                 mixture_fraction_pdf: jnp.ndarray,
                                 diss_rate: jnp.ndarray,
                                 viscous_diss: jnp.ndarray,
                                 temp_guess: jnp.ndarray,
                                 state_guess: FlameletState):
        """Traceable twin of :meth:`_picard_update`.

        Same update as :meth:`_picard_update`, but the forward solve is
        the bounded :meth:`FlameletSolver._newton_loop_lax_steady` (no
        BDF fallback), as in :meth:`evaluate_flamelet_traceable`.

        Returns
        -------
        tuple
            ``(state, temperature, update, residual, newton_success)``.
        """
        pressure, h_ox, h_fu = params
        state, _, _, newton_success = (
            self.fwd_solver._newton_loop_lax_steady(
                self._steady_newton_fn,
                self._steady_newton_jac,
                state_guess,
                self.config["newton"]["maxiter"],
                self.config["newton"]["tol"],
                diss_rate,
                viscous_diss,
                temp_guess,
                pressure,
                h_ox,
                h_fu,
            )
        )
        temp = self.fwd_solver.gov_eqns.pyro_gas.get_temperature_from_enthalpy(
            state.enthalpy, state.mass_fractions, temp_guess
        )

        rt, dh_dk = self._picard_sensitivity(
            state,
            mixture_fraction_pdf,
            diss_rate,
            viscous_diss,
            temp_guess,
            pressure
        )
        density = 1.0 / jnp.sum(
            (rt / pressure) * mixture_fraction_pdf
        )
        energy = jnp.sum(
            (state.enthalpy - rt) * mixture_fraction_pdf
        )
        # Ideal-gas p-update under the Favre PDF: p = rho_sim <R T>, i.e.
        # p_new = p rho_sim / rho_hat, whose fixed point is rho_hat = rho_sim.
        dp = density_sim * jnp.sum(
            mixture_fraction_pdf * rt
        ) - pressure
        dh = (energy_sim - energy) / dh_dk

        update = jnp.array([
            dp,
            dh,
            dh  # Assumes fixed \Delta h = h_ox - h_fu
        ])
        residual = jnp.array([
            density - density_sim,
            energy - energy_sim
        ])
        return state, temp, update, residual, newton_success

    def warmup(self,
               params: jnp.ndarray,
               mixture_fraction_pdf: jnp.ndarray,
               diss_rate: jnp.ndarray,
               viscous_diss: jnp.ndarray,
               temp_wmp: jnp.ndarray,
               state_wmp: FlameletState):
        """Trigger JIT compilation of the forward and adjoint solves.

        Runs one full :meth:`FlameletSolver.solve` followed by one
        :meth:`enthalpy_gradient` and one :meth:`eos_gradient` so that
        the JIT cost is paid up front rather than during the first
        consistency iteration.
        """
        pressure, h_ox, h_fu = params

        if self.config["verbosity"]:
            print("Compressible EOS: warming up forward solver")

        t_wmp = time.time()
        s_wmp, _ = self.fwd_solver.solve(
            self.config["verbosity"],
            self.config["newton"]["maxiter"],
            self.config["newton"]["tol"],
            self.config["bdf"]["newton"]["maxiter"],
            self.config["bdf"]["newton"]["tol"],
            self.config["bdf"]["time_step"],
            self.config["bdf"]["maxsteps"],
            True,
            self.config["max_attempts"],
            diss_rate,
            viscous_diss,
            temp_wmp,
            pressure,
            h_ox,
            h_fu,
            state_wmp
        )
        s_wmp.enthalpy.block_until_ready()
        if self.config["verbosity"]:
            print(f"EOS: warmup time: {(time.time() - t_wmp):.4e} s")

        if self.config["verbosity"]:
            print("Compressible EOS: warming up h-only adjoint solver")

        t_wmp = time.time()
        _, adj_wmp, _ = self.enthalpy_gradient(
            state_wmp,
            mixture_fraction_pdf,
            diss_rate,
            viscous_diss,
            temp_wmp,
            pressure,
        )
        adj_wmp.enthalpy.block_until_ready()
        if self.config["verbosity"]:
            print(f"EOS: warmup time: {(time.time()-t_wmp):.4e} s")
            print("EOS: warming up full adjoint solver")

        t_wmp = time.time()
        _, (adj_wmp, _) = self.eos_gradient(
            state_wmp,
            mixture_fraction_pdf,
            diss_rate,
            viscous_diss,
            temp_wmp,
            pressure,
        )
        adj_wmp.enthalpy.block_until_ready()
        if self.config["verbosity"]:
            print(f"EOS: warmup time: {(time.time()-t_wmp):.4e} s")

        return

    def ensure_consistency(self,
                           density_sim: jnp.float64,
                           energy_sim: jnp.float64,
                           params: jnp.ndarray,
                           mixture_fraction_pdf: jnp.ndarray,
                           diss_rate: jnp.ndarray,
                           viscous_diss: jnp.ndarray,
                           temp_guess: jnp.ndarray,
                           state_guess: FlameletState):
        """Iterate ``(p, h_ox, h_fu)`` until filtered EOS matches target.

        Repeatedly calls :meth:`_gauss_newton_update` or
        :meth:`_picard_update` (selected by
        ``config["eos"]["update_method"]``), applying a damped update
        ``params + a * v`` with ``a = config["eos"]["update_size"]``.
        Stops when the scaled step ``|| (dp / p_ref, dh_ox / h_ref) ||``
        (:meth:`_step_norm`) falls below ``config["eos"]["tol"]`` or
        when ``config["eos"]["maxiter"]`` iterations have been
        performed.

        Parameters
        ----------
        density_sim, energy_sim : float
            Target filtered (Reynolds-averaged) density and Favre-
            averaged internal energy provided by the host compressible
            solver.
        params : jnp.ndarray
            Initial ``(pressure, h_ox, h_fu)``.
        mixture_fraction_pdf, diss_rate, viscous_diss, temp_guess,
        state_guess
            See :meth:`evaluate_flamelet`.

        Returns
        -------
        tuple
            ``(state, temperature, params, it, delta, residual,
            history, success)``.  ``residual`` is the per-iteration
            squared residual history, ``history`` is the per-iteration
            ``(<h>, <T>)`` history under the PDF, and ``success`` is
            always ``False`` (the trailing flag is reserved for
            future use).

        Raises
        ------
        ValueError
            If ``config["eos"]["update_method"]`` is not one of
            ``"gauss_newton"`` or ``"picard"``.
        """
        state = state_guess
        temp = temp_guess

        a = self.config["eos"]["update_size"]

        update_method = self.config["eos"]["update_method"]
        if update_method == "gauss_newton":
            update_fn = self._gauss_newton_update
            if self.config["verbosity"]:
                print("EOS: using Gauss-Newton update")
        elif update_method == "picard":
            update_fn = self._picard_update
            if self.config["verbosity"]:
                print("EOS: using Picard update")
        else:
            raise ValueError(f"Available {update_method} not implemented")

        residual = np.full(self.config["eos"]["maxiter"], np.nan)
        history = np.full(
            (self.config["eos"]["maxiter"], 2), np.nan
        )
        for it in range(self.config["eos"]["maxiter"]):
            t_iter = time.time()
            state, temp, v, res = update_fn(
                density_sim,
                energy_sim,
                params,
                mixture_fraction_pdf,
                diss_rate,
                viscous_diss,
                temp,
                state
            )
            v.block_until_ready()
            cost_val = jnp.linalg.norm(self._scaled_residual(res))**2
            delta = self._step_norm(v)
            if self.config["verbosity"]:
                print(f"EOS iteration {it}: "
                      f"time: {(time.time()-t_iter):.4e} s"
                      f", residual = {cost_val:.4e}"
                      f", |v| = {delta:.4e}"
                      ", new params = [{:s}]".format(
                          ", ".join([
                              f"{a:.4e}" for a in params + a * v
                          ])
                      ))
            params = params + a * v
            residual[it] = cost_val
            history[it] = np.array([
                jnp.sum(state.enthalpy * mixture_fraction_pdf),
                jnp.sum(temp * mixture_fraction_pdf)
            ])
            if delta < self.config["eos"]["tol"]:
                if self.config["verbosity"]:
                    print(f"EOS converged at iteration {it}")

                break

        return state, temp, params, it, delta, residual, history, False

    def ensure_consistency_traceable(self,
                                     density_sim: jnp.float64,
                                     energy_sim: jnp.float64,
                                     params: jnp.ndarray,
                                     mixture_fraction_pdf: jnp.ndarray,
                                     diss_rate: jnp.ndarray,
                                     viscous_diss: jnp.ndarray,
                                     temp_guess: jnp.ndarray,
                                     state_guess: FlameletState):
        """Bounded, traceable/batchable twin of :meth:`ensure_consistency`.

        Runs a ``jax.lax.while_loop`` that stops as soon as ``|v| < tol``
        (or ``config["eos"]["maxiter"]`` iterations have been performed,
        whichever comes first) -- rather than a Python ``for`` loop with
        an early ``break`` (which can't be traced), and rather than an
        earlier version of this method that used a fixed-``maxiter``
        ``jax.lax.scan`` with converged-lane masking: that scan always
        paid for the full ``maxiter`` forward+adjoint passes even when
        every point converged on iteration 0 (confirmed empirically --
        see the plan's Stage 5 GPU-scaling notes -- a ~10x waste on a
        batch that happened to all converge immediately). Under
        ``jax.vmap``, JAX's own batching rule for ``lax.while_loop``
        already freezes a lane's carry once *that lane's* predicate goes
        false, while the whole batch keeps running until the *slowest*
        lane's predicate does -- so a mixed batch still pays for its
        hardest point's iteration count, but no longer pays ``maxiter``
        for every point regardless of difficulty. No manual masking is
        needed here (unlike the scan version): since the loop only calls
        ``body_fn`` while not yet converged, every call's update is
        unconditionally the right one to apply.

        ``update_method`` may be ``"gauss_newton"`` (uses
        :meth:`_gauss_newton_update_traceable`, built on
        :meth:`evaluate_flamelet_traceable`) or ``"picard"`` (uses
        :meth:`_picard_update_traceable`). Neither has a BDF fallback;
        see :meth:`evaluate_flamelet_traceable`'s docstring.

        Returns
        -------
        tuple
            ``(state, temp, params, it, delta, residual_hist,
            newton_success_hist, converged)`` -- ``it`` is the iteration
            index at which ``converged`` first became ``True`` (or
            ``maxiter - 1`` if it never did), matching
            :meth:`ensure_consistency`'s convention.
            ``residual_hist``/``newton_success_hist`` are length-
            ``maxiter`` per-iteration histories, ``nan``/``False``-filled
            past the iteration where the loop actually stopped (a
            correctness improvement over the old scan version, which
            filled those slots with repeated recomputations at the
            frozen, already-converged params instead of leaving them
            empty -- no caller currently reads these histories, but the
            new values are the more honest ones).
        """
        return self._consistency_loop_traceable(
            density_sim, energy_sim, params, mixture_fraction_pdf,
            diss_rate, viscous_diss, temp_guess, state_guess,
        )[:8]

    def ensure_consistency_traceable_history(self,
                                             density_sim: jnp.float64,
                                             energy_sim: jnp.float64,
                                             params: jnp.ndarray,
                                             mixture_fraction_pdf: jnp.ndarray,
                                             diss_rate: jnp.ndarray,
                                             viscous_diss: jnp.ndarray,
                                             temp_guess: jnp.ndarray,
                                             state_guess: FlameletState):
        """:meth:`ensure_consistency_traceable` plus per-iteration
        histories.

        Returns
        -------
        tuple
            The 8 fields of :meth:`ensure_consistency_traceable`,
            followed by a dict of length-``maxiter`` histories
            (``nan``-filled past the last iteration). Entry ``k`` is
            evaluated at the parameters *entering* iteration ``k``, so
            entry 0 corresponds to the initial ``params``:

            - ``"params"``: ``(maxiter, 3)`` ``(p, h_ox, h_fu)``
            - ``"density"``, ``"energy"``: reconstructed (Favre) density
              ``1 / <R T / p>`` and internal energy ``<h - R T>``
            - ``"enthalpy"``, ``"temperature"``: PDF-weighted ``h``, ``T``
            - ``"residual"``: ``(maxiter, 2)`` scaled residual components
              (see :meth:`_residual_scale`)

        ``residual_hist`` holds the squared norm of the scaled residual;
        the loop stops on :meth:`_step_norm`.
        """
        return self._consistency_loop_traceable(
            density_sim, energy_sim, params, mixture_fraction_pdf,
            diss_rate, viscous_diss, temp_guess, state_guess,
        )

    def _consistency_loop_traceable(self,
                                    density_sim: jnp.float64,
                                    energy_sim: jnp.float64,
                                    params: jnp.ndarray,
                                    mixture_fraction_pdf: jnp.ndarray,
                                    diss_rate: jnp.ndarray,
                                    viscous_diss: jnp.ndarray,
                                    temp_guess: jnp.ndarray,
                                    state_guess: FlameletState):
        """Shared ``lax.while_loop`` behind
        :meth:`ensure_consistency_traceable` and
        :meth:`ensure_consistency_traceable_history`."""
        update_method = self.config["eos"]["update_method"]
        if update_method == "gauss_newton":
            update_fn = self._gauss_newton_update_traceable
        elif update_method == "picard":
            update_fn = self._picard_update_traceable
        else:
            raise ValueError(f"Available {update_method} not implemented")

        a = self.config["eos"]["update_size"]
        tol = self.config["eos"]["tol"]
        maxiter = self.config["eos"]["maxiter"]
        gov_eqns = self.fwd_solver.gov_eqns

        def cond_fn(carry):
            _, _, _, it, _, converged, _, _, _ = carry
            return jnp.logical_and(jnp.logical_not(converged), it < maxiter)

        def body_fn(carry):
            (state, temp, params, it, _, _, residual_hist,
             newton_success_hist, history) = carry
            (state_new, temp_new, update, residual,
             newton_success) = update_fn(
                density_sim, energy_sim, params, mixture_fraction_pdf,
                diss_rate, viscous_diss, temp, state
            )
            new_delta = self._step_norm(update)
            new_converged = new_delta < tol
            new_params = params + a * update
            res_scaled = self._scaled_residual(residual)
            cost_val = jnp.linalg.norm(res_scaled) ** 2

            rt = gov_eqns.compressible_eos_rt(
                _state_to_array(state_new), temp_new, params[0]
            )
            history = {
                "params": history["params"].at[it].set(params),
                "density": history["density"].at[it].set(
                    1.0 / jnp.sum(rt / params[0] * mixture_fraction_pdf)
                ),
                "energy": history["energy"].at[it].set(
                    jnp.sum((state_new.enthalpy - rt) * mixture_fraction_pdf)
                ),
                "enthalpy": history["enthalpy"].at[it].set(
                    jnp.sum(state_new.enthalpy * mixture_fraction_pdf)
                ),
                "temperature": history["temperature"].at[it].set(
                    jnp.sum(temp_new * mixture_fraction_pdf)
                ),
                "residual": history["residual"].at[it].set(res_scaled),
            }

            return (
                state_new, temp_new, new_params, it + 1, new_delta,
                new_converged,
                residual_hist.at[it].set(cost_val),
                newton_success_hist.at[it].set(newton_success),
                history,
            )

        history_init = {
            "params": jnp.full((maxiter, 3), jnp.nan),
            "density": jnp.full(maxiter, jnp.nan),
            "energy": jnp.full(maxiter, jnp.nan),
            "enthalpy": jnp.full(maxiter, jnp.nan),
            "temperature": jnp.full(maxiter, jnp.nan),
            "residual": jnp.full((maxiter, 2), jnp.nan),
        }
        carry_init = (
            state_guess, temp_guess, params,
            jnp.array(0, dtype=jnp.int32), jnp.array(jnp.inf),
            jnp.array(False),
            jnp.full(maxiter, jnp.nan),
            jnp.zeros(maxiter, dtype=bool),
            history_init,
        )
        (state, temp, params, it, delta, converged, residual_hist,
         newton_success_hist, history) = jax.lax.while_loop(
            cond_fn, body_fn, carry_init
        )

        return (
            state, temp, params, it - 1, delta,
            residual_hist, newton_success_hist, converged, history,
        )

    @partial(jax.jit, static_argnums=0)
    def ensure_consistency_batch(self,
                                 density_sim: jnp.ndarray,
                                 energy_sim: jnp.ndarray,
                                 params: jnp.ndarray,
                                 mixture_fraction_pdf: jnp.ndarray,
                                 diss_rate: jnp.ndarray,
                                 viscous_diss: jnp.ndarray,
                                 temp_guess: jnp.ndarray,
                                 state_guess: FlameletState):
        """Batched twin of :meth:`ensure_consistency_traceable` via
        ``jax.vmap``, for many points at once sharing the same initial
        ``params`` guess -- the fixed physical baseline boundary
        conditions, the same for every point (see the plan's Stage 1
        correction / ``FlameletModel.baseline_params`` in
        ``synthetic_data.py``). Only what varies per point
        (``density_sim``/``energy_sim``/``mixture_fraction_pdf``/
        ``diss_rate``/``viscous_diss``/``temp_guess``/``state_guess``) is
        batched; ``self`` and ``params`` stay closed-over/shared, the
        same sharing pattern already used by
        :meth:`FlameletSolver.flamelet_newton_step`'s ``static_argnums``.

        Returns
        -------
        tuple
            Same fields as :meth:`ensure_consistency_traceable`, each
            batched along its leading axis.
        """
        return jax.vmap(
            self.ensure_consistency_traceable,
            in_axes=(0, 0, None, 0, 0, 0, 0, 0),
        )(
            density_sim, energy_sim, params, mixture_fraction_pdf,
            diss_rate, viscous_diss, temp_guess, state_guess,
        )

    @partial(jax.jit, static_argnums=0)
    def ensure_consistency_batch_history(self,
                                         density_sim: jnp.ndarray,
                                         energy_sim: jnp.ndarray,
                                         params: jnp.ndarray,
                                         mixture_fraction_pdf: jnp.ndarray,
                                         diss_rate: jnp.ndarray,
                                         viscous_diss: jnp.ndarray,
                                         temp_guess: jnp.ndarray,
                                         state_guess: FlameletState):
        """Batched twin of :meth:`ensure_consistency_traceable_history`;
        same batching convention as :meth:`ensure_consistency_batch`.

        Note: ``self`` is a static argument, so the update method, step
        size, and iteration limits are baked in at trace time. After
        changing ``self.config``, clear this method's cache (or build a
        new :class:`CompressibleEOS`) before calling it again.
        """
        return jax.vmap(
            self.ensure_consistency_traceable_history,
            in_axes=(0, 0, None, 0, 0, 0, 0, 0),
        )(
            density_sim, energy_sim, params, mixture_fraction_pdf,
            diss_rate, viscous_diss, temp_guess, state_guess,
        )
