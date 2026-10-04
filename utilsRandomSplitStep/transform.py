import numpy as np

def wigner_to_m2_physical(W, dx, Napo):
    """
    Inverse Wigner transform with interpolation in x.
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