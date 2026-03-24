import numpy as np
from typing import Union


def get_wavenumber(omega: Union[float, np.ndarray], h: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Calculate wavenumber from the surface gravity wave dispersion relation using Newton's method.

    Parameters
    ----------
    omega : float or np.ndarray
        Angular frequency (rad/s)
    h : float or np.ndarray
        Water depth (m)

    Returns
    -------
    k : float or np.ndarray
        Wavenumber (rad/m)
    """
    g = 9.81
    k = omega / np.sqrt(g * h)

    f = g * k * np.tanh(k * h) - omega**2

    while np.max(np.abs(f)) > 1e-10:
        dfdk = g * k * h * ((1 / np.cosh(k * h)) ** 2) + g * np.tanh(k * h)
        k = k - f / dfdk
        f = g * k * np.tanh(k * h) - omega**2

    # Handling the zero case
    if np.isscalar(k):
        k = 0 if omega == 0 else k
    else:
        k[omega == 0] = 0

    return k
