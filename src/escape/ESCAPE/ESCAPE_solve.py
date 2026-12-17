from pathlib import Path
import numpy as np
import shutil
from scipy.interpolate import interp1d

from escape.ESCAPE.ESCAPE_api import ESCAPE
from escape.helpers.ped_width_proxy import ped_top_width, check_top_method
from escape.helpers.impurity_dilution import dilution_factor
from escape.saarelma_connor import bc_ig_helpers as bcig


SC_PARAM_DEFAULTS = {
    'psi_N_inner_boundary': 0.85,
    'nFC_threshold': None,
    'nCX_threshold': None,
    'initial_guess': 'tanh',
    'x_method': 'radas',
}


def ESCAPE_solve(
    sc_params,
    epednn_params,
    Z_eff = 1,
    Z_i = 1,
    impurity_dilution = None,
    P_tot_e = None,
    tanh_center_psiN = None,
    psiN_pwg = None,
    ped_width_method = 'tanh+grad',
    EPED_pw_only = True,
    equil_params = None,
    kprof_params = None,
    quasineutral_flag = True,
    T_rat_flag = True,
    T_rat = 1,
    pol_norm = False,
    species = 'D',
    regime_flag = 'PT H-mode',
    ESCAPE_iter_max = 50,
    ESCAPE_tol_max = 1e-5,
    out_dir = None,
    verbose = False,
    epednn_model = None,
    on_iteration = None,
):
    """Solve for a self-consistent pedestal by iterating Saarelma-Connor and EPEDNN.

    Each iteration solves the Saarelma-Connor n_e pedestal at the current T_e,
    shifts the core n_e to meet it, runs EPEDNN for the pedestal pressure and
    width, and rebuilds T_e with an EPED1 tanh pedestal (core T_e shifted to
    match). The loop stops when the summed relative change of pedestal height
    and width falls below ``ESCAPE_tol_max``.

    Parameters
    ----------
    sc_params : dict
        Saarelma-Connor settings: the ``init_saarelmaconnor`` keys (defaults in
        SC_PARAM_DEFAULTS), ``model`` (only 'uncoupled' is allowed), the n_e
        boundary inputs read by bc_ig_helpers.resolve_fixed_ne_bcs (fixed
        through the loop, except a 'Saarelma2023' gradient), and any
        keyword of the chosen solver. Modified in place.
    epednn_params : dict
        ``epednn_model`` ('EPED1', 'EPED_SPARC' or 'EPED_SCOPING') and
        ``pres_gfile`` (True takes the g-file pressure for beta_N).
    Z_eff : float
        Effective charge.
    Z_i : int
        Main-ion charge; only 1 is supported.
    impurity_dilution : str or None
        'carbon' (C6+) or None (no impurities); see helpers.impurity_dilution.
    P_tot_e : float
        Heating power to the electrons (W).
    tanh_center_psiN : float or None
        psi_N centre of the first-iteration 'tanh' n_e guess. It is mapped to
        x (m) and clipped inside (x_inner, 0); a value >= 1 falls back to the
        midpoint default. None leaves sc_params['tanh_center'] as given.
    psiN_pwg : float or None
        psi_N pedestal top of the first-iteration 'tanh_linear' n_e guess,
        mapped to x and clipped inside (x_inner, 0) as sc_params['x_pwg'].
    ped_width_method : str
        helpers.ped_width_proxy method that locates the first-iteration n_e
        pedestal top where EPEDNN reads neped (see ped_top_width).
    EPED_pw_only : bool
        True reads neped at the previous EPEDNN width after the first
        iteration; False reads it at the ``ped_width_method`` top every iteration.
    equil_params, kprof_params : dict
        Equilibrium and kinetic-profile inputs of ESCAPE_state.
    quasineutral_flag, T_rat_flag : bool
        Only True is supported (n_i = n_e, T_i = T_rat T_e).
    T_rat : float
        T_i / T_e.
    pol_norm : bool
        True if the poloidal flux is not divided by 2 pi (COCOS 7 is False).
    species : {'D', 'D-T'}
        Main-ion species.
    regime_flag : str
        Only 'PT H-mode' is supported.
    ESCAPE_iter_max : int
        Maximum number of ESCAPE iterations.
    ESCAPE_tol_max : float
        Convergence tolerance on the EPEDNN height + width change.
    out_dir : str or None
        If given, the directory is emptied and gets one ESCAPE_iter_{k}.npy
        (the iteration dict) per iteration.
    verbose : bool
        Verbose output from the state and solvers.
    epednn_model : object or None
        An already loaded EPEDNN model of the type named in
        epednn_params['epednn_model']; None loads it in setup_epednn.
    on_iteration : callable or None
        Called as on_iteration(ESCAPE_iter, sol) at the end of each iteration.
        ``sol`` is a shallow copy of the saved dict plus 'betan' and
        'T_e_pres' (eV, the T_e the Saarelma-Connor solve used); its arrays
        and 'SOLVE_KW' are shared with the running solve, so copy to keep them.

    Returns
    -------
    ESCAPE
        The state after the last iteration, holding the final n_e and T_e.

    Notes
    -----
    All n_e boundary values (n_e(0), the Neumann dn_e/dx and the uncoupled
    dn_e/dx(x=-inf)) are fixed once before the loop by
    bc_ig_helpers.resolve_fixed_ne_bcs and checked after each solve. The
    exception is sc_params['dne_method'] = 'Saarelma2023' (ne_grad_bc_loc =
    'outer', needs tau_par): the separatrix gradient -n_e(0)/sqrt(D_SOL tau_par)
    depends on the solved D_SOL, so each solve recomputes it from the fixed n_e(0)
    and tau_par. Each iteration saves the value it used as 'dne_dx_bc' (and
    'D_sol'). The T_e
    pedestal is T(psi) = T_sep + aT0 {tanh[2(1 - psi_mid)/Delta]
    - tanh[2(psi - psi_mid)/Delta]} on [1 - Delta, 1], with Delta the EPEDNN
    width and aT0 set so that p_ped = n_e,ped T_e,ped (1 + fd T_rat).
    """
    sc_params = {**SC_PARAM_DEFAULTS, **sc_params} # caller's keys override defaults
    check_top_method(ped_width_method) # fail before the setup, not on the first EPEDNN call
    if 'impurity_dilution' in sc_params:
        raise ValueError("sc_params['impurity_dilution'] is no longer used: pass "
                         "impurity_dilution to ESCAPE_solve instead.")

    # Guards
    if not T_rat_flag:
        raise NotImplementedError("ESCAPE_solve: T_rat_flag=False is not yet implemented; Ti is not yet fully supported through its profiles, only through T_rat.")
    if not quasineutral_flag:
        raise NotImplementedError("ESCAPE_solve: quasineutral_flag=False is not yet implemented; n_i is not yet fully supported through its profiles, only through quasineutral_flag=True.")
    if Z_i != 1:
        raise NotImplementedError("ESCAPE_solve: Z_i != 1 is not yet implemented; n_i is not yet fully supported through its profiles, only through Z_i=1.")
    if regime_flag not in ['PT H-mode']:
        raise NotImplementedError(f"ESCAPE_solve: regime_flag={regime_flag} is not yet implemented.")
    if sc_params['model'] not in ['uncoupled']:
        raise NotImplementedError(f"ESCAPE_solve: model={sc_params['model']} is not yet implemented (or ready for use).")

    state = ESCAPE(
        Z_eff = Z_eff,
        Z_i = Z_i,
        impurity_dilution = impurity_dilution,
        P_tot_e = P_tot_e,
        equil_params = equil_params,
        kprof_params = kprof_params,
        quasineutral_flag = quasineutral_flag,
        T_rat_flag = T_rat_flag,
        T_rat = T_rat,
        pol_norm = pol_norm,
        species = species,
        regime_flag = regime_flag,
        verbose = verbose,
    )
    print("Initial state built.")

    # n_e boundary values, fixed for every Saarelma-Connor solve
    sc_model = state._normalise_model(sc_params['model'])
    ne_bcs_fixed = bcig.resolve_fixed_ne_bcs(state, sc_params, sc_model)
    sc_params['dne_method'] = ne_bcs_fixed['dne_method']
    sc_params['dne_dx_bc'] = ne_bcs_fixed['dne_dx_bc']
    if sc_model == 'uncoupled':
        sc_params['dne_dx_neginf'] = ne_bcs_fixed['dne_dx_neginf']
    C_where = ("" if ne_bcs_fixed['psi_N_dne_dx_neginf'] is None
               else f"read at psi_N = {ne_bcs_fixed['psi_N_dne_dx_neginf']:.4f}, ")
    C_msg = ("" if sc_model != 'uncoupled' else
             f"\n  dn_e/dx(x=-inf)       = {ne_bcs_fixed['dne_dx_neginf']:.4e} m^-4 "
             f"({C_where}{ne_bcs_fixed['dne_dx_neginf_source']})")
    if ne_bcs_fixed['dne_method'] == 'Saarelma2023':
        # Saarelma et al. 2023 Eq. (20): dn_e/dx(0) = -n_e(0) / sqrt(D_SOL tau_par)
        # depends on D_SOL = D_ped(0) of the solved profiles, so the solver
        # recomputes it in each solve (every Picard iteration); only n_e(0) and
        # tau_par are held fixed.
        sc_params['tau_par'] = ne_bcs_fixed['tau_par']
        bc_line = (f"\n  dn_e/dx(psi_N = {ne_bcs_fixed['psi_N_bc']:.4f}) = -n_e(0)/sqrt(D_SOL tau_par), "
                   f"tau_par = {ne_bcs_fixed['tau_par']:.4e} s (Saarelma2023; recomputed each solve)")
    else:
        bc_line = (f"\n  dn_e/dx(psi_N = {ne_bcs_fixed['psi_N_bc']:.4f}) = {ne_bcs_fixed['dne_dx_bc']:.4e} m^-4 "
                   f"({ne_bcs_fixed['dne_dx_bc_source']})")
    print(f"Fixed n_e BCs (Neumann at {ne_bcs_fixed['loc']} boundary):"
          f"\n  n_e(psi_N = 1)        = {ne_bcs_fixed['ne_x0']:.4e} m^-3 ({ne_bcs_fixed['ne_x0_source']})"
          f"{bc_line}{C_msg}")

    state.setup_epednn(model=epednn_params['epednn_model'], epednn_model=epednn_model)
    print("One-time EPEDNN setup was successful.")

    # Empty the output directory
    if out_dir is not None:
        out_dir_p = Path(out_dir)
        out_dir_p.mkdir(parents=True, exist_ok=True)
        for path in out_dir_p.iterdir():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()

    psi_N_Te_new = None
    T_prof_keV = None
    pedestal_height = None
    pedestal_width = None
    betan = -1 # not yet calculated
    psi_Te_in = np.asarray(state.psi_Te_eval, dtype=float).copy() # core T_e, the loop keeps these points every iteration
    n_Te_ped = int(sc_params.get('x_res', 40)) # pedestal T_e points = Saarelma-Connor resolution
    state.ne_ped_width = []

    # psi_N <-> x map
    psi_N_pres = np.asarray(state.psi_N_pres, dtype=float)
    x_grid_full = np.asarray(state.r_psi, dtype=float) - float(state.r_psi[-1])
    psi_to_x = interp1d(psi_N_pres, x_grid_full, kind='linear',bounds_error=False, fill_value='extrapolate')
    x_to_psi = interp1d(x_grid_full,psi_N_pres, kind='linear',bounds_error=False, fill_value='extrapolate')

    # First-iteration guess, read before the loop sets initial_guess to 'state'
    if sc_params.get('initial_guess') == "tanh_linear":
        initial_guess_0 = "tanh_linear"
    elif sc_params.get('initial_guess') == "state":
        initial_guess_0 = "state"
    else:
        initial_guess_0 = "tanh"

    # ----------------------------- ESCAPE LOOP -----------------------------#
    for ESCAPE_iter in range(ESCAPE_iter_max):
        print("------------------------------------------------")
        print(f"ESCAPE Loop Iter {ESCAPE_iter}")

        if ESCAPE_iter == 0:
            sc_params['initial_guess'] = initial_guess_0
        else:
            sc_params['initial_guess'] = "state"

        # SAARELMA-CONNOR SOLVE
        state.init_saarelmaconnor(params=sc_params)

        # tanh initial-guess centre: psi_N -> x, kept strictly inside (x_inner, 0)
        if ESCAPE_iter == 0 and tanh_center_psiN is not None and tanh_center_psiN >= 1.0:
            print(f"tanh_center: psi_N = {tanh_center_psiN:.4f} >= 1 (at/past the separatrix); "
                  f"dropped, using the tanh_center=None default")
            sc_params['tanh_center'] = None
            state.tanh_center_used = None
        elif ESCAPE_iter == 0 and tanh_center_psiN is not None:
            xc = float(psi_to_x(tanh_center_psiN))
            x_in = float(state.x_inner)
            margin = 0.02 * abs(x_in)
            xc_clip = float(np.clip(xc, x_in + margin, -margin))
            if xc_clip != xc:
                print(f"tanh_center: psi_N = {tanh_center_psiN:.4f} -> x = {xc:.4e} m lies "
                      f"outside (x_inner, 0) = ({x_in:.4e}, 0) m; clipped to {xc_clip:.4e} m")
            sc_params['tanh_center'] = xc_clip
            state.tanh_center_used = xc_clip

        # 'tanh_linear' pedestal top: psi_N -> x, kept strictly inside (x_inner, 0)
        if ESCAPE_iter == 0 and psiN_pwg is not None:
            xp = float(psi_to_x(psiN_pwg))
            x_in = float(state.x_inner)
            margin = 0.02 * abs(x_in)
            xp_clip = float(np.clip(xp, x_in + margin, -margin))
            if xp_clip != xp:
                print(f"x_pwg: psi_N = {psiN_pwg:.4f} -> x = {xp:.4e} m lies "
                      f"outside (x_inner, 0) = ({x_in:.4e}, 0) m; clipped to {xp_clip:.4e} m")
            sc_params['x_pwg'] = xp_clip
            state.x_pwg_used = xp_clip

        res = state.solve_scmodel(**sc_params)
        bcig.check_fixed_ne_bcs(state, ne_bcs_fixed, sc_model, ESCAPE_iter)
        x_sol, ne_sol = res['x'], res['ne']
        nFC_sol, nCX_sol = res['nFC'], res['nCX']
        T_e_pres, psi_N_pres = res['T_e_pres'], res['psi_N_pres']
        sol = {'x': x_sol, 'ne': ne_sol, 'nFC': nFC_sol, 'nCX': nCX_sol,
               'T_e_pres': T_e_pres, 'psi_N': psi_N_pres,'SOLVE_KW': sc_params}

        # Shift the core n_e to meet the new pedestal top
        psi_N_core = np.linspace(0, state.psi_N_inner_boundary, 75)
        _n_e_core = interp1d(state.psi_ne_eval, state.n_e, kind='linear', bounds_error=False, fill_value='extrapolate')(psi_N_core)
        n_e_core_at_ped = interp1d(state.psi_ne_eval, state.n_e, kind='linear', bounds_error=False, fill_value='extrapolate')(state.psi_N_inner_boundary)
        ne_ped_at_top = interp1d(x_sol, ne_sol, kind='linear', bounds_error=False, fill_value='extrapolate')(state.x_inner)
        delta = ne_ped_at_top - n_e_core_at_ped
        n_e_core = _n_e_core + delta

        # Full (core + pedestal) n_e
        psi_N_ped = interp1d(state.x_init, state.psi_N_pres, kind='linear', bounds_error=False, fill_value='extrapolate')(x_sol)
        psi_N_plasma = np.concatenate([psi_N_core[:-1], psi_N_ped])
        n_e_plasma = np.concatenate([n_e_core[:-1], ne_sol])

        state.set_kprof_params({
            'n_e': n_e_plasma,   'psin_ne': psi_N_plasma,
            'nFC': nFC_sol,      'psin_nFC': x_to_psi(x_sol),
            'nCX': nCX_sol,      'psin_nCX': x_to_psi(x_sol),
        })

        # EPEDNN SOLVE with the updated state
        if ESCAPE_iter == 0:
            pedestal_height_prev = 0.0
            pedestal_width_prev = 0.0
            pw = ped_top_width(state.psi_ne_eval, state.n_e, method=ped_width_method)
            print(f"First-iteration pedestal top ({ped_width_method}): psi_N = {1.0 - pw:.4f}")
            state.ped_width_method = ped_width_method
            state.ne_ped_width.append(float(pw))
            pedestal_height, pedestal_width, betan = state.feed_epednn(model=epednn_params['epednn_model'], psin_ped=pw, pres_gfile=epednn_params['pres_gfile'])
        elif EPED_pw_only:
            pedestal_height_prev, pedestal_width_prev = pedestal_height, pedestal_width
            pedestal_height, pedestal_width, betan = state.feed_epednn(model=epednn_params['epednn_model'], psin_ped=pedestal_width_prev, pres_gfile=epednn_params['pres_gfile'])
        elif not EPED_pw_only:
            pedestal_height_prev, pedestal_width_prev = pedestal_height, pedestal_width
            pw = ped_top_width(state.psi_ne_eval, state.n_e, method=ped_width_method)
            state.ne_ped_width.append(float(pw))
            pedestal_height, pedestal_width, betan = state.feed_epednn(model=epednn_params['epednn_model'], psin_ped=pw, pres_gfile=epednn_params['pres_gfile'])

        if ESCAPE_iter > 0:
            eped_tol = abs((pedestal_height - pedestal_height_prev) / pedestal_height_prev) + abs((pedestal_width - pedestal_width_prev) / pedestal_width_prev)
            print(f"Normalized pedestal pressure height and width tolerance: {eped_tol}")
            sol['loop_tol'] = eped_tol

        # New T_e pedestal: EPED1 tanh form
        Delta = float(pedestal_width)
        psi_mid = 1.0 - 0.5 * Delta
        psi_ped = 1.0 - Delta
        ne_ped_val = float(interp1d(state.psi_ne_eval, state.n_e, kind='linear',bounds_error=False, fill_value='extrapolate')(psi_ped))
        T_sep_eV = float(np.asarray(state.T_e)[-1] * 1e3)
        eV_to_J = 1.602176634e-19
        if T_rat_flag:
            fd = dilution_factor(state.impurity_dilution, state.Z_eff, state.Z_i)
            Te_ped_eV = (float(pedestal_height) * 1.0e6 / ( (1+fd*state.T_rat) * ne_ped_val)) / eV_to_J
        else:
            raise NotImplementedError("ESCAPE_solve: T_rat_flag=False is not yet implemented; Ti is not yet supported through its profiles, only through T_rat.")
        tanh_peak = 2.0 * np.tanh(1.0)  # shape-function maximum on [psi_ped, 1]
        aT0 = (Te_ped_eV - T_sep_eV) / tanh_peak

        def _eped1_tanh_Te(psi_N):
            return T_sep_eV + aT0 * (
                np.tanh(2.0 * (1.0 - psi_mid) / Delta)
                - np.tanh(2.0 * (psi_N - psi_mid) / Delta)
            )

        psi_tanh = np.linspace(psi_ped, 1.0, n_Te_ped)
        Te_tanh_eV = _eped1_tanh_Te(psi_tanh)

        psi_prev = np.asarray(state.psi_Te_eval, dtype=float)
        Te_prev_keV = np.asarray(state.T_e, dtype=float)

        # Shift the core T_e to meet the new pedestal at psi_ped
        Te_prev_keV_ped = interp1d(psi_prev, Te_prev_keV, kind='linear', bounds_error=False, fill_value='extrapolate')(psi_ped)
        Te_tanh_eV_ped = interp1d(psi_tanh, Te_tanh_eV / 1e3, kind='linear', bounds_error=False, fill_value='extrapolate')(psi_ped)
        T_e_offset = Te_tanh_eV_ped - Te_prev_keV_ped

        # Full T_e: the core stays on the input grid points below psi_ped, so
        # the grid does not grow from iteration to iteration
        psi_core = psi_Te_in[psi_Te_in < psi_ped]
        Te_core_keV = interp1d(psi_prev, Te_prev_keV, kind='linear', bounds_error=False, fill_value='extrapolate')(psi_core)
        psi_N_Te_new = np.concatenate([psi_core, psi_tanh])
        T_prof_keV = np.concatenate([Te_core_keV + T_e_offset, Te_tanh_eV / 1e3])

        if T_rat_flag:
            state.set_kprof_params({'T_e': T_prof_keV, 'psin_Te': psi_N_Te_new})
        else:
            raise NotImplementedError("ESCAPE_solve: T_rat_flag=False is not yet implemented; Ti is not yet supported through its profiles, only through T_rat.")

        # Save the iteration
        sol['psi_Te_eval'] = state.psi_Te_eval
        sol['T_e'] = state.T_e
        sol['psi_ne_eval'] = state.psi_ne_eval
        sol['n_e'] = state.n_e
        sol['Te_ped_eV'] = float(Te_ped_eV)
        sol['ne_ped_val'] = float(ne_ped_val)
        sol['psi_ped'] = float(psi_ped)
        sol['ped_width_method'] = ped_width_method
        sol['pedestal_height'] = float(pedestal_height)
        sol['pedestal_width'] = float(pedestal_width)
        sol['model'] = res['model']
        sol['diagnostics'] = res['diagnostics']
        sol['ne_bcs_fixed'] = dict(ne_bcs_fixed)
        sol['dne_dx_bc'] = state.ne_bcs.dne_dx # Neumann value this solve imposed (varies only for Saarelma2023)
        sol['D_sol'] = state.ne_bcs.D_sol # D_SOL = D_ped(0) (m^2/s) behind it; None unless Saarelma2023
        if out_dir is not None:
            np.save(f'{out_dir_p}/ESCAPE_iter_{ESCAPE_iter}.npy', sol, allow_pickle=True)
        if on_iteration is not None:
            on_iteration(ESCAPE_iter, {**sol, 'betan': betan, 'T_e_pres': T_e_pres})

        if ESCAPE_iter > 0:
            if abs(eped_tol) < ESCAPE_tol_max:
                break

    return state