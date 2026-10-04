import numpy as np

def compute_W_initial(u0_padded, dx):
    """
    Initial Wigner function W(0, x, k) from a padded coherent source.

    Parameters
    ----------
    u0_padded : (Ntot,) complex  — source on the full padded grid
    dx        : float — spatial step [m]

    Output
    -------
    W : (Ntot, Ntot) complex — W(x, k)
    """
    Ntot = len(u0_padded)
    iy = (np.fft.fftfreq(Ntot, d=1) * Ntot).astype(int)
    ix = np.arange(Ntot)

    i_plus  = (ix[:, None] + iy[None, :]) % Ntot
    i_minus = (ix[:, None] - iy[None, :]) % Ntot

    F = u0_padded[i_plus] * np.conj(u0_padded[i_minus])
    W = np.fft.fft(F, axis=1) * dx
    return W

def compute_Q_initial(u0_padded: np.ndarray, dx: float) -> np.ndarray:
    """
    Initial pseudo Wigner function
    Parameters
    ----------
    u0_padded : (Ntot,) complex
    dx        : spatial step [m]

    Returns
    -------
    Q : (Ntot, Ntot) complex
    """

    Ntot = len(u0_padded)

    iy = (np.fft.fftfreq(Ntot, d=1) * Ntot).astype(int)
    ix = np.arange(Ntot)

    i_plus = (ix[:, None] + iy[None, :]) % Ntot

    i_minus = (ix[:, None] - iy[None, :]) % Ntot

    F = (u0_padded[i_plus]* u0_padded[i_minus])

    Q = np.fft.fft(F, axis=1) * dx

    return Q

