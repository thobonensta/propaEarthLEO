import numpy as np


def gaussian_covariance_spectrum(kx, sigma2, lc):
    """
    Ĉ(k) = TF de C(x) = sigma^2 exp(-x²/(2 lc²))
    """
    return sigma2 * np.sqrt(2 * np.pi) * lc * np.exp(-0.5 * (lc * kx) ** 2)


def build_C_tilde(sigma2, lc, Ntot, dx):
    # C_tilde(k) sur la grille k native
    k_axis = np.fft.fftfreq(Ntot, d=dx / (2 * np.pi))
    return sigma2 * lc * np.sqrt(2 * np.pi) * np.exp(-lc**2 * k_axis**2 / 2)

def generate_dn_spectral(N, dz,dx, sigma2, lc):
    """
    Génère δn(x) réel tel que <δn(x)δn(x')> = C(x-x') = sigma² exp(-|x-x'|²/(2lc²))

    Synthèse spectrale :
        δn̂(k) = sqrt(Ĉ(k) / (N*dx)) * ξ(k)
        δn(x) = IFFT(δn̂) * N
    """
    kx = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    C_hat = gaussian_covariance_spectrum(kx, sigma2, lc)

    xi = (np.random.randn(N) + 1j * np.random.randn(N)) / np.sqrt(2)

    # Normalize by the length in transverse direction (Fourier)
    # Normalize by the coherent length
    dn_hat = np.sqrt(2*C_hat / (dz * N * dx)) * xi
    dn = np.fft.ifft(dn_hat) * N

    return np.real(dn)


