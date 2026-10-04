import numpy as np

def step_anomalous_wigner(Q, P_prop, P_collision_pad):
    Nx, Nk = Q.shape
    Nk_pad = len(P_collision_pad)

    pad_left = (Nk_pad - Nk) // 2
    pad_right = pad_left + Nk

    # ---------------------------------------------------------
    # Half propagation in x -> Strang splitting
    # ---------------------------------------------------------
    Qq = np.fft.fft(Q, axis=0) / np.sqrt(Nx)
    Qq *= P_prop
    Q = np.fft.ifft(Qq, axis=0) * np.sqrt(Nx)

    # ---------------------------------------------------------
    # Collision in xi
    # ---------------------------------------------------------
    Qpad = np.zeros(
        (Nx, Nk_pad),
        dtype=complex
    )

    Qpad[:, pad_left:pad_right] = Q

    Qxi = np.fft.fft(
        Qpad,
        axis=1
    ) / np.sqrt(Nk_pad)

    Qxi *= P_collision_pad[np.newaxis, :]

    Qpad = np.fft.ifft(
        Qxi,
        axis=1
    ) * np.sqrt(Nk_pad)

    Q = Qpad[:, pad_left:pad_right]

    # ---------------------------------------------------------
    # second half propagation in x -> Strang splitting
    # ---------------------------------------------------------
    Qq = np.fft.fft(Q, axis=0) / np.sqrt(Nx)
    Qq *= P_prop
    Q = np.fft.ifft(Qq, axis=0) * np.sqrt(Nx)

    return Q

def step_wigner(W, P_transport, P_collision_pad):
    """
    One Strang step with spectral padding for the collision operator.
    """

    Nx, Nk = W.shape
    Nk_pad = len(P_collision_pad)

    pad_left = (Nk_pad - Nk)//2
    pad_right = pad_left + Nk

    # -----------------------------
    # 1) half transport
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
