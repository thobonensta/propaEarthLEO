import numpy as np
from utilsRandomSplitStep.WignerRandomOperators import build_wigner_collision_screen

def compute_W_initial(u0_padded: np.ndarray, dx: float) -> np.ndarray:
    """
    Initial Wigner function W(0, x, k) from a padded coherent source.

        W(0, x, k) = int exp(-j k y) u0(x + y/2) u0*(x - y/2) dy

    iy built in native FFT order: 0, 1, ..., N/2, -N/2, ..., -1

    Parameters
    ----------
    u0_padded : (Ntot,) complex  — source on the full padded grid
    dx        : float — spatial step [m]

    Returns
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



def build_wigner_transport_propagator(k0: float, kappa: float,
                              dz: float, dx: float,
                              Ntot: int):
    """
    Pre-compute SSF phase screens for one full step dz on the padded grid.

    Transport (FFT over x, axis 0):
        W(q, k) *= exp( i q k / k0 * dz ) * exp( kappa k / (2 k0) * dz )

    Collision (FFT over k, axis 1):
        W(x, xi) *= exp( k0^2 n^2 ( C_tilde(xi) - C0 ) * dz )

    Parameters
    ----------
    k0      : wave-number [rad/m]
    kappa   : absorption coefficient
    dz      : propagation step [m]
    dx      : transverse spatial step [m]
    Ntot    : total number of points including padding
    C_tilde : (Ntot,) FT of C(y) on native k-grid
    C0      : C(0) = variance of n fluctuations
    n_mean  : mean refractive index

    Returns
    -------
    P_transport : (Ntot, Ntot) full-step transport screen in (q, k)
    P_collision : (Ntot,)      full-step collision screen in xi
    """
    q_axis = 2 * np.pi * np.fft.fftfreq(Ntot, d=dx)
    k_axis = 2 * np.pi * np.fft.fftfreq(Ntot, d=2 * dx)

    Q, K = np.meshgrid(q_axis, k_axis, indexing='ij')
    P_transport = np.exp(1j*( Q * K / k0 ) * dz/2)

    return P_transport


def build_apodisation_W(A_full: np.ndarray, Ntot: int) -> np.ndarray:
    """
    Build the 2D apodisation screen for W in (x, y) space.

        A_screen(x, y) = A(x + y/2) * conj(A(x - y/2))

    iy in native FFT order — directly compatible with ifft(W, axis=1).

    Parameters
    ----------
    A_full : (Ntot,) real apodisation window on the padded grid
    Ntot   : int

    Returns
    -------
    A_screen : (Ntot, Ntot) complex
    """
    iy = (np.fft.fftfreq(Ntot, d=1) * Ntot).astype(int)
    ix = np.arange(Ntot)

    i_plus  = (ix[:, None] + iy[None, :]) % Ntot
    i_minus = (ix[:, None] - iy[None, :]) % Ntot

    return A_full[i_plus] * np.conj(A_full[i_minus])


def step_wigner(W, P_transport, P_collision_pad):
    """
    One Strang step with spectral padding for the collision operator.
    """

    Nx, Nk = W.shape
    Nk_pad = len(P_collision_pad)

    pad_left = (Nk_pad - Nk)//2
    pad_right = pad_left + Nk

    # -----------------------------
    # 1) half transport (unchanged)
    # -----------------------------

    Wq = np.fft.fft(W, axis=0)/np.sqrt(Nx)
    Wq *= P_transport
    W = np.fft.ifft(Wq, axis=0)*np.sqrt(Nx)

    # -----------------------------
    # 2) collision with padding
    # -----------------------------
    # zero-pad in k
    Wpad = np.zeros((Nx, Nk_pad), dtype=complex)
    Wpad[:, pad_left:pad_right] = W

    # FFT in k -> ξ
    Wxi = np.fft.fft(Wpad, axis=1)/np.sqrt(Nk_pad)

    # multiply collision screen
    Wxi *= P_collision_pad[np.newaxis, :]

    # back to k
    Wpad = np.fft.ifft(Wxi, axis=1)*np.sqrt(Nk_pad)

    # crop back
    W = Wpad[:, pad_left:pad_right]

    # -----------------------------
    # 3) second half transport
    # -----------------------------
    Wq = np.fft.fft(W, axis=0)/np.sqrt(Nx)
    Wq *= P_transport
    W = np.fft.ifft(Wq, axis=0)*np.sqrt(Nx)

    return W


def apply_apodisation_W(W: np.ndarray, A_screen: np.ndarray,
                         dx: float) -> np.ndarray:
    """
    Apply apodisation to W(x, k) via (x, y) space.

        1. IFFT over k  ->  m2(x, y)
        2. multiply by A_screen
        3. FFT over y   ->  back to W(x, k)

    Parameters
    ----------
    W        : (Ntot, Ntot) complex
    A_screen : (Ntot, Ntot) — output of build_apodisation_W
    dx       : float

    Returns
    -------
    W : (Ntot, Ntot) complex
    """
    m2_xy = np.fft.ifft(W, axis=1) / dx
    m2_xy *= A_screen
    return np.fft.fft(m2_xy, axis=1) * dx


def wigner_to_m2_physical(W, dx, Napo):
    """
    Correct inverse Wigner transform with interpolation in x.
    """

    Ntot = W.shape[0]

    # m2(x,y)
    # ---- inverse Wigner with k -> 2k ----
    Nk = W.shape[1]

    W_pad = np.zeros((Ntot, 2 * Nk), dtype=complex)
    W_pad[:, :Nk // 2] = W[:, :Nk // 2]
    W_pad[:, -Nk // 2:] = W[:, -Nk // 2:]

    m2_xy = np.fft.ifft(W_pad, axis=1) * 2 / dx

    # grids
    i1 = np.arange(Ntot)
    i2 = np.arange(Ntot)
    I1, I2 = np.meshgrid(i1, i2, indexing='ij')

    # continuous coordinates in index units
    j_float = (I1 + I2) / 2.0      # x index (fractional!)
    Ny = m2_xy.shape[1]  # = 2*Ntot after padding
    m_index = (I1 - I2) % Ny   # y index (integer)

    # periodic linear interpolation in x
    j0 = np.floor(j_float).astype(int) % Ntot
    j1 = (j0 + 1) % Ntot
    alpha = j_float - j0

    m2_full = (1 - alpha) * m2_xy[j0, m_index] + alpha * m2_xy[j1, m_index]

    # remove apodisation padding
    return m2_full[Napo:-Napo, Napo:-Napo]

def build_C_tilde(sigma2, lc, Ntot, dx):
    # C_tilde(k) sur la grille k native
    k_axis = np.fft.fftfreq(Ntot, d=dx / (2 * np.pi))
    return sigma2 * lc * np.sqrt(2 * np.pi) * np.exp(-lc**2 * k_axis**2 / 2)

def build_C_tilde_vonKarman(Cn2, L0, Ntot, dx):

    # EXACTEMENT le même axe k que pour le Gaussien
    k_axis = np.fft.fftfreq(
        Ntot,
        d=dx / (2 * np.pi)
    )

    # Transformation C_W(y) = C(2y)
    L0_eff = L0 / 2
    Cn2_eff = 2**(2/3) * Cn2

    return (
        (6 * np.pi / 5)
        * 0.033
        * Cn2_eff
        * (
            k_axis**2
            + (2*np.pi/L0_eff)**2
        )**(-5/6)
    )

