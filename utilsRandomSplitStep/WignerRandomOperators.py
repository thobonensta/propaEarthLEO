import numpy as np

def build_wigner_collision_screen(k0, dz, dx, Ctilde, n_mean=1.0):
    """
    Precompute the collision operator in space (diagonal).

    Parameters
    ----------
    k0      : wave-number
    dz      : propagation step
    dx      : transverse spatial step
    Ctilde  : Spectrum of turbulence
    n_mean  : background refractive index - can only be constant

    Output
    -------
    P_collision : (Ntot, Ntot) full-step diagonal collision operator.
    """
    # ---- covariance C(ξ) = FFT_k^{-1}[C̃] - Wiener-Kintchine
    C_xi = np.fft.ifft(Ctilde) / dx
    # ---- subtract C(0) to conserve power
    C0 = C_xi[0].real

    P_collision = np.exp(k0**2 * n_mean**2 * (C_xi - C0) * dz)

    return P_collision

def build_wigner_transport_propagator(k0, kappa,dz, dx,Ntot):
    """
    Pre-compute the transport operator for Wigner.

    Parameters
    ----------
    k0      : wave-number [rad/m]
    kappa   : absorption coefficient
    dz      : propagation step [m]
    dx      : transverse spatial step [m]
    Ntot    : total number of points including padding

    Output
    -------
    P_transport : (Ntot, Ntot) full-step transport screen in (q, k)
    """
    q_axis = 2 * np.pi * np.fft.fftfreq(Ntot, d=dx)
    k_axis = 2 * np.pi * np.fft.fftfreq(Ntot, d=2 * dx)

    Q, K = np.meshgrid(q_axis, k_axis, indexing='ij')
    P_transport = np.exp(1j*( Q * K / k0 ) * dz/2)

    return P_transport

    return P_transport

def build_P_propagator_anomalous(k0, kappa, dz, dx, Ntot):
    """
    Precompute propagator for the pseudo Wigner tau = Wigner(E[u u]). In this case we have
    a diffusion operator

    Fourier variable q is conjugate to x.
    k is the Wigner variable conjugate to xi.
    """

    q_axis = 2 * np.pi * np.fft.fftfreq(Ntot, d=dx)
    # Same k grid as your Wigner representation
    k_axis = 2 * np.pi * np.fft.fftfreq(Ntot, d=2 * dx)

    Qq, K = np.meshgrid(q_axis, k_axis, indexing="ij")

    exponent = (
            1j * Qq ** 2 / (4 * k0)
            - kappa * Qq / (2 * k0)
            + 1j * K ** 2 / k0
    )

    return np.exp(exponent * dz / 2)


def build_anomalous_collision_screen(k0, dz, dx, Ctilde, n_mean=1.0):
    """
    Pre-compute collision operator for the pseudo Wigner tau = Wigner(E[u u]).
    """

    C_xi = np.fft.ifft(Ctilde) / dx
    C0 = C_xi[0].real

    P_collision = np.exp(
        -k0 ** 2 * n_mean ** 2
        * (C_xi + C0)
        * dz
    )

    return P_collision

def build_apodisation_W(A_full, Ntot):
    """
    Build the 2D apodisation screen for W in (x, y) space.
    Avoid spurious reflections on the domain boundaries.

    Parameters
    ----------
    A_full : (Ntot,) real apodisation window on the padded grid
    Ntot   : int

    Output
    -------
    A_screen : (Ntot, Ntot) complex -> apodisation based on the given window
    """
    iy = (np.fft.fftfreq(Ntot, d=1) * Ntot).astype(int)
    ix = np.arange(Ntot)

    i_plus  = (ix[:, None] + iy[None, :]) % Ntot
    i_minus = (ix[:, None] - iy[None, :]) % Ntot

    return A_full[i_plus] * np.conj(A_full[i_minus])