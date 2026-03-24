import numpy as np
import scipy.signal as sig
from typing import Optional, Union
from utils.spectral_utils import psd, csd, get_frequency_range
from utils.wave_utils import get_wavenumber


def benilov_decomposition(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    fs: float,
    mab: float,
    rho: float,
    f_low: Optional[float] = None,
    f_high: Optional[float] = None,
    **kwargs,
) -> dict[str, float]:
    """
    Benilov wave-turbulence decomposition to estimate wave and turbulence
    components of the Reynolds stress. (Benilov & Filyushkin, 1970)

    Parameters
    ----------
    u : np.ndarray
        x-component of velocity (m/s)
    v : np.ndarray
        y-component of velocity (m/s)
    w : np.ndarray
        z-component of velocity (m/s)
    fs : float
        sampling frequency (Hz)
    p: : np.ndarray
        pressure (dbar)
    mab : float
        meters above bed for pressure sensor
    rho : float
        fluid density (kg / m^3)
    f_low : float, optional
        lower frequency bound of spectral sum
    f_high : float, optional
        upper frequency bound of spectral sum
    kwargs: Additional arguments passed to spectral_utils.psd/csd.
            See spectral_utils.psd for parameter definitions.

    Returns
    -------
    Dictionary of turbulent and wave momentum flux components

    References
    ----------
    Benilov, A. Y., & Filyushkin, B. N. (1970). Application of methods of linear filtration to an analysis of
        fluctuations in the surface layer of the sea. Izv., Acad. Sci., USSR, Atmos. Oceanic Phys, 68, 810-819.
    """

    g = 9.81
    h = 1e4 * np.nanmean(p) / (rho * g) + mab  # Average water depth before detrending

    u = sig.detrend(u)
    v = sig.detrend(v)
    w = sig.detrend(w)
    p = sig.detrend(p)

    # Getting sea surface elevation spectrum
    f, P_pp = psd(p, fs, **kwargs)
    df = np.max(np.diff(f))
    omega = 2 * np.pi * f
    k = get_wavenumber(omega, h)
    attenuation_correction = 1e4 * np.cosh(k * h) / (rho * g * np.cosh(k * mab))
    P_etaeta = P_pp * (attenuation_correction**2)

    # All the velocity components
    _, P_uu = psd(u, fs, **kwargs)
    _, P_up = csd(u, p, fs, **kwargs)
    P_ueta = P_up * attenuation_correction

    _, P_vv = psd(v, fs, **kwargs)
    _, P_vp = csd(v, p, fs, **kwargs)
    P_veta = P_vp * attenuation_correction

    _, P_ww = psd(w, fs, **kwargs)
    _, P_wp = csd(w, p, fs, **kwargs)
    P_weta = P_wp * attenuation_correction

    # Velocity cross spectra
    _, P_uw = csd(u, w, fs, **kwargs)
    _, P_vw = csd(v, w, fs, **kwargs)
    _, P_uv = csd(u, v, fs, **kwargs)

    # Defining frequency range
    start_index, end_index = get_frequency_range(f, f_low, f_high)

    # Calculating wave spectra
    P_uwave_uwave = P_ueta * np.conj(P_ueta) / P_etaeta
    P_vwave_vwave = P_veta * np.conj(P_veta) / P_etaeta
    P_wwave_wwave = P_weta * np.conj(P_weta) / P_etaeta
    P_uwave_wwave = P_ueta * np.conj(P_weta) / P_etaeta
    P_uwave_vwave = P_ueta * np.conj(P_veta) / P_etaeta
    P_vwave_wwave = P_veta * np.conj(P_weta) / P_etaeta

    # Calculating turbulent spectra
    P_ut_ut = P_uu - P_uwave_uwave
    P_ut_wt = P_uw - P_uwave_wwave
    P_ut_vt = P_uv - P_uwave_vwave
    P_vt_vt = P_vv - P_vwave_vwave
    P_vt_wt = P_vw - P_vwave_wwave
    P_wt_wt = P_ww - P_wwave_wwave

    # Summing them to get Reynolds stresses
    out = {}
    out["uu_turb"] = np.nansum(np.real(P_ut_ut[start_index:end_index]) * df)
    out["uu_wave"] = np.nansum(np.real(P_uwave_uwave[start_index:end_index]) * df)
    out["vv_turb"] = np.nansum(np.real(P_vt_vt[start_index:end_index]) * df)
    out["vv_wave"] = np.nansum(np.real(P_vwave_vwave[start_index:end_index]) * df)
    out["ww_turb"] = np.nansum(np.real(P_wt_wt[start_index:end_index]) * df)
    out["ww_wave"] = np.nansum(np.real(P_wwave_wwave[start_index:end_index]) * df)
    out["uw_turb"] = np.nansum(np.real(P_ut_wt[start_index:end_index]) * df)
    out["uw_wave"] = np.nansum(np.real(P_uwave_wwave[start_index:end_index]) * df)
    out["vw_turb"] = np.nansum(np.real(P_vt_wt[start_index:end_index]) * df)
    out["vw_wave"] = np.nansum(np.real(P_vwave_wwave[start_index:end_index]) * df)
    out["uv_turb"] = np.nansum(np.real(P_ut_vt[start_index:end_index]) * df)
    out["uv_wave"] = np.nansum(np.real(P_uwave_vwave[start_index:end_index]) * df)

    return out


def phase_decomposition(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    fs: float,
    f_low: Optional[float] = None,
    f_high: Optional[float] = None,
    f_wave_low: Optional[float] = None,
    f_wave_high: Optional[float] = None,
    **kwargs,
):
    """
    Bricker & Monismith (2007) phase method for wave-turbulence decomposition. Unlike the Benilov method, no
    pressure data are required.

    Parameters
    ----------
    u : np.ndarray
        x-component of velocity (m/s)
    v : np.ndarray
        y-component of velocity (m/s)
    w : np.ndarray
        z-component of velocity (m/s)
    fs : float
        sampling frequency (Hz)
    f_low : float, optional
        lower frequency bound of spectral sum
    f_high : float, optional
        upper frequency bound of spectral sum
    f_wave_low : float, optional
        lower frequency bound of wave range. If not specified, the range is assumed to start at 0.35 f_max below
        the wave peak f_max
    f_wave_high : float, optional
        upper frequency bound of the wave range. If not specified, the range is assumed to end at 0.8 f_max above
        the wave peak f_max
    kwargs: Additional arguments passed to spectral_utils.psd/csd.
            See spectral_utils.psd for parameter definitions.

    Returns
    -------
    Dictionary of turbulent and wave momentum flux components

    References
    ----------
    Bricker, J. D., & Monismith, S. G. (2007). Spectral wave–turbulence decomposition. Journal of Atmospheric and
        Oceanic Technology, 24(8), 1479-1487.

    """

    out = {}

    u = sig.detrend(u)
    v = sig.detrend(v)
    w = sig.detrend(w)

    # All the velocity components
    _, P_uu = psd(u, fs=fs, **kwargs)
    _, P_vv = psd(v, fs=fs, **kwargs)
    _, P_ww = psd(w, fs=fs, **kwargs)

    # Velocity cross spectra
    _, P_uw = csd(u, w, fs=fs, **kwargs)
    _, P_vw = csd(v, w, fs=fs, **kwargs)
    f, P_uv = csd(u, v, fs=fs, **kwargs)

    phase_uw = np.arctan2(np.imag(P_uw), np.real(P_uw))
    phase_vw = np.arctan2(np.imag(P_vw), np.real(P_vw))
    phase_uv = np.arctan2(np.imag(P_uv), np.real(P_uv))
    df = np.nanmax(np.diff(f))

    # Searching for the wave peak within a reasonable range of frequencies --
    # adjust this for each data set
    if f_wave_low and f_wave_high:
        waverange = np.where(((f > f_wave_low) & (f < f_wave_high)))[0]
    else:
        f_offset = 0.07  # Assume wave peak is not below this value
        width_ratio_low = 0.35  # Wave range below the wave peak (fraction of peak frequency)
        width_ratio_high = 0.8  # Wave range above the peak
        offset = np.sum(f <= f_offset)
        u_idx_max = np.argmax(P_uu[(f > f_offset) & (f < 1)]) + offset
        f_max = f[u_idx_max]
        waverange = np.arange(
            max(u_idx_max - (f_max * width_ratio_low) // df, 0),
            min(u_idx_max + (f_max * width_ratio_high) // df, len(f) - 1),
        ).astype(int)
    interprange = np.arange(1, np.nanargmin(np.abs(f - 1))).astype(int)

    # Separating the turbulent portion from the full spectrum
    Puu_turb = P_uu[interprange]
    fuu = f[interprange]
    Puu_turb = np.delete(Puu_turb, waverange - interprange[0])
    fuu = np.delete(fuu, waverange - interprange[0])
    Puu_turb = Puu_turb[fuu > 0]
    fuu = fuu[fuu > 0]

    Pvv_turb = P_vv[interprange]
    fvv = f[interprange]
    Pvv_turb = np.delete(Pvv_turb, waverange - interprange[0])
    fvv = np.delete(fvv, waverange - interprange[0])
    Pvv_turb = Pvv_turb[fvv > 0]
    fvv = fvv[fvv > 0]

    Pww_turb = P_ww[interprange]
    fww = f[interprange]
    Pww_turb = np.delete(Pww_turb, waverange - interprange[0])
    fww = np.delete(fww, waverange - interprange[0])
    Pww_turb = Pww_turb[fww > 0]
    fww = fww[fww > 0]

    # Linear interpolation over turbulent spectra
    F = np.log(fuu)
    P = np.log(Puu_turb)
    Puu = np.polyfit(F, P, deg=1)
    Puuhat = np.exp(np.polyval(Puu, np.log(f)))

    F = np.log(fvv)
    P = np.log(Pvv_turb)
    Pvv = np.polyfit(F, P, deg=1)
    Pvvhat = np.exp(np.polyval(Pvv, np.log(f)))

    F = np.log(fww)
    P = np.log(Pww_turb)
    Pww = np.polyfit(F, P, deg=1)
    Pwwhat = np.exp(np.polyval(Pww, np.log(f)))

    # Wave spectra strictly above the interpolation line
    Puu_wave = P_uu[waverange] - Puuhat[waverange]
    Puu_wave[Puu_wave < 0] = 0
    Pvv_wave = P_vv[waverange] - Pvvhat[waverange]
    Pvv_wave[Pvv_wave < 0] = 0
    Pww_wave = P_ww[waverange] - Pwwhat[waverange]
    Pww_wave[Pww_wave < 0] = 0

    # Wave Fourier components
    Um_wave = np.sqrt(Puu_wave * df)
    Vm_wave = np.sqrt(Pvv_wave * df)
    Wm_wave = np.sqrt(Pww_wave * df)

    # Wave reynolds stress
    out["uw_wave"] = np.nansum(Um_wave * Wm_wave * np.cos(phase_uw[waverange]))
    out["uv_wave"] = np.nansum(Um_wave * Vm_wave * np.cos(phase_uv[waverange]))
    out["vw_wave"] = np.nansum(Vm_wave * Wm_wave * np.cos(phase_vw[waverange]))

    out["uu_wave"] = np.nansum(Puu_wave * df)
    out["vv_wave"] = np.nansum(Pvv_wave * df)
    out["ww_wave"] = np.nansum(Pww_wave * df)

    # Defining frequency range for full stress summation
    start_index, end_index = get_frequency_range(f, f_low, f_high)

    # Full reynolds stresses
    uu = np.nansum(np.real(P_uu[start_index:end_index]) * df)
    uv = np.nansum(np.real(P_uv[start_index:end_index]) * df)
    uw = np.nansum(np.real(P_uw[start_index:end_index]) * df)
    vv = np.nansum(np.real(P_vv[start_index:end_index]) * df)
    vw = np.nansum(np.real(P_vw[start_index:end_index]) * df)
    ww = np.nansum(np.real(P_ww[start_index:end_index]) * df)

    # Turbulent reynolds stresses
    out["uu_turb"] = uu - out["uu_wave"]
    out["vv_turb"] = vv - out["vv_wave"]
    out["ww_turb"] = ww - out["ww_wave"]
    out["uw_turb"] = uw - out["uw_wave"]
    out["uv_turb"] = uv - out["uv_wave"]
    out["vw_turb"] = vw - out["vw_wave"]

    return out


def dmd(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    fs: float,
    f_wave_low: float,
    f_wave_high: float,
    rank_truncation: Union[int, float] = 0.05,
    time_delay_size: Optional[int] = None,
    return_time_series: bool = False,
) -> dict:
    """
    Estimate Reynolds stresses with the DMD-based wave-turbulence decomposition of Chavez-Dorado et al. (2025).
    This function is a Python port (with various simplifications) of the MATLAB implementation found here:
    https://github.com/DiBenedettoLab/Wave-Turbulence_DMD

    Parameters
    ----------
    u : np.ndarray
        x-component of velocity (m/s)
    v : np.ndarray
        y-component of velocity (m/s)
    w : np.ndarray
        z-component of velocity (m/s)
    fs : float
        sampling frequency (Hz)
    f_wave_low : float
        Lower bound (Hz) of the wave frequency band.
    f_wave_high : float
        Upper bound (Hz) of the wave frequency band.
    rank_truncation : int or float, optional
        Controls how many DMD modes are retained after SVD. If a float, modes are kept if their corresponding
        singular value is at least `rank_truncation` times the largest singular value. If an int, exactly that many
        modes are kept. Defaults to 0.05.
    time_delay_size : int, optional
        Number of time-lag rows in the Hankel embedding matrix. Defaults to `N // 5`.
    return_time_series : bool, optional
        If True, also return the decomposed wave and turbulence time series for each velocity component. Defaults to
        False.

    Returns
    -------
    out : dict
        Dictionary with turbulence Reynolds stress components: `uu_turb`, `vv_turb`, `ww_turb`,
        `uw_turb`, `vw_turb`, `uv_turb`, each a scalar. If `return_time_series` is True, also
        includes `u_wave`, `u_turb`, `v_wave`, `v_turb`, `w_wave`, `w_turb`, each length N-1.

    References
    ----------
    Schmid, P. J. (2010). Dynamic mode decomposition of numerical and experimental data. Journal of fluid mechanics,
        656, 5-28.
    Chávez-Dorado, J., Scherl, I., & DiBenedetto, M. (2025). Wave and turbulence separation using dynamic mode
        decomposition. Journal of Atmospheric and Oceanic Technology, 42(5), 509-526.
    """

    def _decompose(signal: np.ndarray, n: int) -> tuple:
        """
        Run DMD on a 1-D signal of length N. Returns (u_wave, u_turb), each length N-1.

        Parameters
        ----------
        signal : np.ndarray
            1-D signal (usually velocity) of length N.
        n : int
            Number of time-lag rows for Hankel embedding.
        """
        raw = signal - np.mean(signal)
        N = len(raw)
        m = N - n

        # Build Hankel matrices: X1[j,i] = raw[i+j], X2[j,i] = raw[i+j+1]
        # Shape (m, n): rows are snapshot indices, columns are lag indices
        idx = np.arange(m)[:, None] + np.arange(n)[None, :]  # (m, n)
        X1 = raw[idx]
        X2 = raw[idx + 1]

        # SVD of X1
        U, s, Vh = np.linalg.svd(X1, full_matrices=False)
        V = Vh.T

        # Rank truncation based on singular values
        if isinstance(rank_truncation, float):
            r = int(np.sum(s >= rank_truncation * s[0]))
            r = max(r, 1)
        else:
            r = int(rank_truncation)

        Ur = U[:, :r]
        Sr_diag = s[:r]
        Vr = V[:, :r]
        Sr_inv = np.diag(1.0 / Sr_diag)

        # Low-rank dynamics matrix and eigendecomposition
        Atilde = Ur.T @ X2 @ Vr @ Sr_inv  # (r, r)
        lambda_, Wr = np.linalg.eig(Atilde)

        # DMD modes and amplitudes
        Phi = X2 @ Vr @ Sr_inv @ Wr  # (m, r)
        alpha1 = Sr_diag * Vr[0, :]  # (r,) first Hankel row scaled by singular values
        b = np.linalg.solve(Wr @ np.diag(lambda_), alpha1)  # (r,)

        # Frequencies from eigenvalues
        dt = 1.0 / fs
        f2 = np.imag(np.log(lambda_)) / (2.0 * np.pi * dt)

        # Select wave modes (both positive and negative frequencies)
        wave_mask = (np.abs(f2) >= f_wave_low) & (np.abs(f2) <= f_wave_high)
        b_wave = b[wave_mask]
        Phi_wave = Phi[:, wave_mask]
        omega_wave = lambda_[wave_mask]

        # Reconstruct wave Hankel block: time_dynamics[k, t] = b_wave[k] * omega_wave[k]^t
        t = np.arange(n)
        time_dynamics = b_wave[:, None] * (omega_wave[:, None] ** t)  # (r_wave, n)
        Xdmd_wave = Phi_wave @ time_dynamics  # (m, n)

        # Unfold Hankel structure: first row (n samples) + last-column tail (m-1 samples)
        u_wave = np.real(np.concatenate([Xdmd_wave[0, :], Xdmd_wave[1:, -1]]))
        u_turb = raw[:-1] - u_wave  # length N-1

        return u_wave, u_turb

    N = len(u)
    n = time_delay_size if time_delay_size is not None else N // 5

    u_wave, u_turb = _decompose(u, n)
    v_wave, v_turb = _decompose(v, n)
    w_wave, w_turb = _decompose(w, n)

    # Reynolds stresses from turbulence components
    out = {
        "uu_turb": np.mean(u_turb**2),
        "vv_turb": np.mean(v_turb**2),
        "ww_turb": np.mean(w_turb**2),
        "uw_turb": np.mean(u_turb * w_turb),
        "vw_turb": np.mean(v_turb * w_turb),
        "uv_turb": np.mean(u_turb * v_turb),
        "uu_wave": np.mean(u_wave**2),
        "vv_wave": np.mean(v_wave**2),
        "ww_wave": np.mean(w_wave**2),
        "uw_wave": np.mean(u_wave * w_wave),
        "vw_wave": np.mean(v_wave * w_wave),
        "uv_wave": np.mean(u_wave * v_wave),
    }

    if return_time_series:
        out["u_wave"] = u_wave
        out["u_turb"] = u_turb
        out["v_wave"] = v_wave
        out["v_turb"] = v_turb
        out["w_wave"] = w_wave
        out["w_turb"] = w_turb

    return out
