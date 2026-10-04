import numpy as np
import matplotlib
for backend in ['MACOSX', 'Qt5Agg', 'TkAgg', 'Agg']:
    try:
        matplotlib.use(backend, force=True)
        import matplotlib.pyplot as plt
        print(f"Using backend: {matplotlib.get_backend()}")
        break
    except Exception as e:
        print(f"Failed to use backend {backend}: {e}")

from utilsSource.ComplexSourcePoint import CSP
from utilsSSF.propaFreeSpace import propa_FS_narrow
from utilsSpace.apodisation import PMLEdgesUpDown
from utilsSSF.transform import FFT, IFFT
from propa_wigner_ssf import (compute_W_initial
                               , build_wigner_transport_propagator, build_apodisation_W,
                               apply_apodisation_W, step_wigner,
                               wigner_to_m2_physical, build_C_tilde_vonKarman)
from utilsRandomSplitStep.WignerRandomOperators import build_wigner_collision_screen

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

def generate_dn_vonKarman_spectral(Ntot,dz,dx,Cn2,L0):

    kx = 2 * np.pi * np.fft.rfftfreq(Ntot,d=dx)

    kappa0 = 2 * np.pi / L0

    S = (
        (6 * np.pi / 5)
        * 0.033
        * Cn2
        * (kx**2 + kappa0**2)**(-5 / 6)
    )

    dkappa = 2 * np.pi / (Ntot * dx)

    Nf = len(kx)

    noise = (
        np.random.normal(size=Nf)
        + 1j * np.random.normal(size=Nf)
    ) / np.sqrt(2)

    # DC réel
    noise[0] = np.random.normal()

    # Nyquist réel
    if Ntot % 2 == 0:
        noise[-1] = np.random.normal()

    amp = np.sqrt(S * dkappa / (2 * np.pi))

    dn = Ntot * np.fft.irfft(amp * noise,n=Ntot)

    return dn


def compute_m2_x(I, X):

    power = np.sum(I)

    if power <= 0:
        return np.nan

    x_mean = np.sum(X * I) / power

    return np.sum((X - x_mean)**2 * I) / power

if __name__ == "__main__":
    # Wave parameters
    c = 3e8
    f = 300e6
    wavelength = c / f
    k0 = 2 * np.pi / wavelength
    # Domain parameters
    zmax = 4e3
    xmax = 512.0
    # Source parameters
    zs = -50.0
    xs = xmax / 2
    w0 = 10 * wavelength
    # Discretisation
    dz = 50 * wavelength
    dx = wavelength / 2
    Nx = int(xmax / dx)
    Nz = int(zmax / dz)
    Napo = int(Nx)//2
    Ntot = Nx + 2 * Napo  # padded grid size

    X = np.arange(Nx) * dx
    xmax = Nx * dx
    Nz = int(round(zmax / dz))
    Z = np.arange(Nz) * dz
    X_centered = X - X[Nx // 2] # centered transverse axis
    # Turbulence parameters
    Cn2 = 1e-13
    L0 = 300*wavelength
    #sig = 1e-9
    #lc = 100*wavelength

    # =============================================================================
    # SOURCE
    # =============================================================================
    print('\n===== CSP source =====')
    u, _ = CSP(zs, xs, w0, 0, k0, dx, Nx)

    # padded source — same for both MC and Wigner
    u_padded = np.zeros(Ntot, dtype=complex)
    u_padded[Napo:-Napo] = u

    # =============================================================================
    # SHARED OPERATORS
    # =============================================================================
    print("===== BUILD OPERATORS =====")

    P_diff = propa_FS_narrow(k0,dz,dx,Ntot) # Scattering operator for narrow angle PWE
    A_full = PMLEdgesUpDown(dz,Nx,Napo,slope=0.8) # PML to avoid spurious reflections

    print("===== FREE SPACE PROPAGATION =====")
    u_0 = np.zeros((Nz,Nx),dtype=np.complex128)
    ux = u_padded.copy()

    for iz in range(Nz):

        # ------------------------------------------------------------
        # Diffraction
        # ------------------------------------------------------------
        U = FFT(ux)
        ux = IFFT(P_diff * U)


        # ------------------------------------------------------------
        # Apodisation
        # ------------------------------------------------------------
        ux *= A_full

        # ------------------------------------------------------------
        # Physical domain
        # ------------------------------------------------------------
        field = ux[Napo:-Napo]

        u_0[iz] = field



    N_MC = 10000
    print()
    print(f"===== Monte-Carlo ({N_MC} runs) =====")
    m1_MC_each = np.zeros((N_MC,Nx),dtype=np.complex128)
    I_MC = np.zeros((Nz, Nx),dtype=np.float64) # intensity
    m2_MC_final = np.zeros((Nx, Nx), dtype=np.complex128) # final m2
    m2_MC_each = np.zeros((N_MC, Nz)) # m2 along the propagation = beam widening
    M2_MC_final = np.zeros(Nx, dtype=np.complex128) # final m2
    for mc in range(N_MC):

        if mc % 100 == 0:
            print(f"  MC {mc}/{N_MC}")

        ux = u_padded.copy()

        for iz in range(Nz):

            # ------------------------------------------------------------
            # Diffraction
            # ------------------------------------------------------------
            U = FFT(ux)
            ux = IFFT(P_diff * U)

            # ------------------------------------------------------------
            # Turbulence phase creen - MPS
            # ------------------------------------------------------------
            dn = generate_dn_vonKarman_spectral(Ntot,dz,dx,Cn2,L0)
            #dn = generate_dn_spectral(Ntot,dz,dx,sig,lc)

            ux *= np.exp(-1j * k0 * dn * dz)

            # ------------------------------------------------------------
            # Apodisation
            # ------------------------------------------------------------
            ux *= A_full

            # ------------------------------------------------------------
            # Physical domain
            # ------------------------------------------------------------
            field = ux[Napo:-Napo]

            # ------------------------------------------------------------
            # Mean intensity
            # ------------------------------------------------------------
            I_MC[iz] += np.abs(field) ** 2

            I = np.abs(field) ** 2

            power = np.sum(I)
            xmean = np.sum(X_centered * I) / power

            m2 = np.sum((X_centered - xmean) ** 2 * I) / power

            m2_MC_each[mc, iz] = m2

            # ------------------------------------------------------------
            # Full coherence ONLY at final z
            # ------------------------------------------------------------
            if iz == Nz - 1:
                m2_MC_final += np.outer(field,np.conj(field))
                M2_MC_final += field**2
                m1_MC_each[mc,:] = field



    I_MC /= N_MC
    m2_MC_final /= N_MC
    M2_MC_final /= N_MC
    m2_mean = np.mean(m2_MC_each, axis=0)
    m2_std = np.std(m2_MC_each, axis=0, ddof=1)

    m2_sem = m2_std / np.sqrt(N_MC)

    m1_final = np.mean(m1_MC_each, axis=0)
    print("  Done.")

    # =============================================================================
    # WIGNER
    # =============================================================================
    print()
    print("===== WIGNER SSF =====")

    # -----------------------------------------------------------------------------
    # Wigner spectrum
    # -----------------------------------------------------------------------------
    C_tilde = build_C_tilde_vonKarman(Cn2,L0,Ntot,dx)
    #leff = lc / 2
    #C_tilde = build_C_tilde(sig,leff,Ntot,dx)
    # ---- covariance C(ξ) = FFT_k^{-1}[C̃] - Wiener-Kintchine
    C_xi = np.fft.ifft(C_tilde) / dx
    C0 = C_xi[0].real

    # -----------------------------------------------------------------------------
    # Propagation for the mean
    # -----------------------------------------------------------------------------
    ux = u_padded.copy()
    u_det = np.zeros((Nz, Nx), dtype=complex)


    for iz in range(Nz):
        U = FFT(ux)
        ux = IFFT(P_diff * U)
        ux *= np.exp(-0.5 * k0 ** 2 * C0 * dz)  # ONLY damping
        ux *= A_full
        u_det[iz] = ux[Napo:-Napo]

    P_det = np.sum(np.abs(u_det) ** 2, axis=1)

    # -----------------------------------------------------------------------------
    # Wigner operators
    # -----------------------------------------------------------------------------
    P_tr = build_wigner_transport_propagator(k0=k0,kappa=0.0,dz=dz,dx=dx,Ntot=Ntot)

    P_col = build_wigner_collision_screen(k0,dz,dx,C_tilde)

    A_screen = build_apodisation_W(A_full,Ntot)

    # -----------------------------------------------------------------------------
    # Initial Wigner function
    # -----------------------------------------------------------------------------
    W = compute_W_initial(u_padded,dx)

    # -----------------------------------------------------------------------------
    # Wigner propagation
    # -----------------------------------------------------------------------------
    I_W = np.zeros((Nz, Nx), dtype=np.float64)

    m2_W_last = None

    for iz in range(Nz):

        # Collision + transport
        W = step_wigner(W,P_tr,P_col)

        # Apodisation
        W = apply_apodisation_W(W,A_screen,dx)

        # ------------------------------------------------------------
        # Intensity
        # ------------------------------------------------------------
        m2_xy = np.fft.ifft(W,axis=1) / dx

        I_W[iz] = np.real(m2_xy[Napo:-Napo, 0])

        # ------------------------------------------------------------
        # Full coherence ONLY at final z
        # ------------------------------------------------------------
        if iz == Nz - 1:
            m2_W_last = wigner_to_m2_physical(W,dx,Napo)

    print("  Done.")

    m2_MC_z = np.array([
        compute_m2_x(I_MC[iz], X_centered)
        for iz in range(Nz)
    ])

    m2_W_z = np.array([
        compute_m2_x(I_W[iz], X_centered)
        for iz in range(Nz)
    ])

    # =============================================================================
    # ERROR METRICS
    # =============================================================================

    error_I = np.zeros(Nz)

    for iz in range(Nz):
        error_I[iz] = np.linalg.norm(I_W[iz] - I_MC[iz])/np.linalg.norm(I_MC[iz])


    error_m2 = np.abs(m2_W_z - m2_MC_z) / np.max(np.abs(m2_MC_z) + 1e-16)


    def build_P_propagator_anomalous(k0, kappa, dz, dx, Ntot):
        """
        Propagator for the anomalous Wigner Q = Wigner(E[u u]).

        Fourier variable q is conjugate to x.
        k is the Wigner variable conjugate to xi.

        PDE:
            dQ/ds =
                -j/(4k0) d_xx Q
                +j*k^2/k0 Q
                +j*kappa/(2k0) d_x Q
                -j*k0(n^2-1) Q
                + collision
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

        C_xi = np.fft.ifft(Ctilde) / dx
        C0 = C_xi[0].real

        P_collision = np.exp(
            -k0 ** 2 * n_mean ** 2
            * (C_xi + C0)
            * dz
        )

        return P_collision


    def step_anomalous_wigner(Q, P_prop, P_collision_pad):

        Nx, Nk = Q.shape
        Nk_pad = len(P_collision_pad)

        pad_left = (Nk_pad - Nk) // 2
        pad_right = pad_left + Nk

        # ---------------------------------------------------------
        # 1) half propagation in x
        # ---------------------------------------------------------
        Qq = np.fft.fft(Q, axis=0) / np.sqrt(Nx)
        Qq *= P_prop
        Q = np.fft.ifft(Qq, axis=0) * np.sqrt(Nx)

        # ---------------------------------------------------------
        # 2) collision in xi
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
        # 3) second half propagation in x
        # ---------------------------------------------------------
        Qq = np.fft.fft(Q, axis=0) / np.sqrt(Nx)
        Qq *= P_prop
        Q = np.fft.ifft(Qq, axis=0) * np.sqrt(Nx)

        return Q


    def compute_Q_initial(u0_padded: np.ndarray, dx: float) -> np.ndarray:
        """
        Initial anomalous Wigner function

            Q(0, x, k) =
                int exp(-j k xi)
                    u0(x + xi/2) u0(x - xi/2) dxi

        Same convention as compute_W_initial(), with
            xi = 2 * iy * dx.

        Therefore:
            Q = FFT(F, axis=1) * dx

        where
            F(x, xi) = u0(x + xi/2) u0(x - xi/2).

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

        i_plus = (
                         ix[:, None] + iy[None, :]
                 ) % Ntot

        i_minus = (
                          ix[:, None] - iy[None, :]
                  ) % Ntot

        # IMPORTANT:
        # no complex conjugation here
        F = (
                u0_padded[i_plus]
                * u0_padded[i_minus]
        )

        Q = np.fft.fft(F, axis=1) * dx

        return Q

    # =============================================================================
    # ANOMALOUS WIGNER OPERATORS
    # =============================================================================

    P_tr_anom = build_P_propagator_anomalous(
        k0=k0,
        kappa=0.0,
        dz=dz,
        dx=dx,
        Ntot=Ntot
    )

    P_col_anom = build_anomalous_collision_screen(
        k0=k0,
        dz=dz,
        dx=dx,
        Ctilde=C_tilde
    )

    # =============================================================================
    # INITIAL CONDITIONS
    # =============================================================================

    Q = compute_Q_initial(
        u_padded,
        dx
    )

    # =============================================================================
    # PROPAGATION
    # =============================================================================

    M2_PDE_z = np.zeros(
        (Nz, Nx),
        dtype=np.complex128
    )

    for iz in range(Nz):
        # ---------------------------------------------------------
        # Anomalous Wigner
        # ---------------------------------------------------------

        Q = step_anomalous_wigner(
            Q,
            P_tr_anom,
            P_col_anom
        )

        Q = apply_apodisation_W(
            Q,
            A_screen,
            dx
        )

        q_xi = (
                np.fft.ifft(Q, axis=1)
                / dx
        )

        q_phys = q_xi[Napo:-Napo, :]

        # xi = 0 -> E[u^2]
        M2_PDE_z[iz] = q_phys[:, 0]

    print(" anomalous Wigner done.")
    M2_PDE = M2_PDE_z[-1]

    err_M2_abs = (
            np.linalg.norm(
                M2_PDE - M2_MC_final
            )
            /
            (
                    np.linalg.norm(M2_MC_final)
                    + 1e-30
            )
    )

    print(
        "Relative L2 error E[u^2] :",
        err_M2_abs
    )

    ratio_M2 = (
            np.abs(M2_PDE)
            /
            (np.abs(M2_MC_final) + 1e-30)
    )

    print(
        "Median |E[u²]_PDE| / |E[u²]_MC| :",
        np.median(ratio_M2)
    )
    # =============================================================================
    # PLOT 1 — FINAL INTENSITY
    # =============================================================================
    d_MC = I_MC[-1].copy()
    d_W = I_W[-1].copy()

    d_MC /= d_MC.max() + 1e-30
    d_W /= d_W.max() + 1e-30

    plt.figure(figsize=(9, 5))
    plt.plot(d_MC,X_centered,'b-',lw=2,label="Monte-Carlo ")
    plt.plot(d_W,X_centered,"r--",lw=2,label="Wigner")
    plt.plot(np.abs(d_W - d_MC),X_centered,":",lw=2,label="|Wigner − MC|")
    plt.ylabel("t [m]")
    plt.xlabel("Normalised intensity ⟨|u|²⟩")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()

    # =============================================================================
    # PLOT 2 — SECOND MOMENT with z
    # =============================================================================
    plt.figure(figsize=(8, 5))
    plt.plot(Z / 1e3,m2_MC_z,'b-',lw=2,label="Monte-Carlo")
    plt.plot(Z / 1e3,m2_W_z,"r--",lw=2,label="Wigner")
    plt.plot(Z / 1e3,error_m2,':',lw=2,label='Relative error')
    plt.xlabel("z [km]")
    plt.ylabel(r"$m_2$")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()

    # =============================================================================
    # PLOT 3 — INTENSITY ERROR with z
    # =============================================================================
    # plt.figure(figsize=(8, 5))
    # plt.plot(Z / 1e3,error_I,lw=2)
    # plt.xlabel("z [km]")
    # plt.ylabel(r"$\|I_W-I_{MC}\|_2/\|I_{MC}\|_2$")
    # plt.grid()
    # plt.tight_layout()
    # plt.show()

    # =============================================================================
    # PLOT 4 — m² ERROR
    # =============================================================================
    plt.figure(figsize=(8, 5))
    plt.plot(Z / 1e3,error_m2,lw=2)
    plt.xlabel("z [km]")
    plt.ylabel("Relative error on $m^2$")
    plt.grid()
    plt.tight_layout()
    plt.show()

    # =============================================================================
    # COHERENCE FINAL
    # =============================================================================

    abs_m2_MC = np.abs(m2_MC_final)
    abs_m2_W = np.abs(m2_W_last)

    vmax = max(abs_m2_MC.max(),abs_m2_W.max())

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13, 5)
    )

    im1 = ax1.pcolormesh(
        X_centered,
        X_centered,
        abs_m2_MC,
        shading="nearest",
        vmin=0,
        vmax=vmax,
        cmap="jet"
    )

    ax1.set_title(
        r"$|m_2(t_1,t_2)|$ — Monte-Carlo"
    )

    ax1.set_xlabel(r"$t_1$ [m]")
    ax1.set_ylabel(r"$t_2$ [m]")

    fig.colorbar(
        im1,
        ax=ax1
    )

    im2 = ax2.pcolormesh(
        X_centered,
        X_centered,
        abs_m2_W,
        shading="nearest",
        vmin=0,
        vmax=vmax,
        cmap="jet"
    )

    ax2.set_title(
        r"$|p_2(t_1,t_2)|$ — Wigner"
    )

    ax2.set_xlabel(r"$t_1$ [m]")
    ax2.set_ylabel(r"$t_2$ [m]")

    fig.colorbar(
        im2,
        ax=ax2
    )


    plt.tight_layout()
    plt.show()

    # =============================================================================
    # COHERENCE ERROR
    # =============================================================================
    coherence_error = np.linalg.norm(m2_W_last - m2_MC_final)/np.linalg.norm(m2_MC_final)


    # =============================================================================
    # COHERENCE DIFFERENCE
    # =============================================================================
    plt.figure(figsize=(7, 6))

    plt.pcolormesh(
        X_centered,
        X_centered,
        np.abs(
            m2_W_last - m2_MC_final
        ),
        shading="nearest",
        cmap="jet",
        vmin=0,
        vmax=vmax
    )

    plt.xlabel(r"$t_1$ [m]")
    plt.ylabel(r"$t_2$ [m]")
    plt.title(r"$|m_2^{Wigner}-m_2^{MC}|$")

    plt.colorbar()
    plt.tight_layout()
    plt.show()

    # =============================================================================
    # CENTRAL COHERENCE CUT
    # =============================================================================

    Nw = m2_W_last.shape[0]
    ic_W = Nw // 2

    Nm = m2_MC_final.shape[0]
    ic_MC = Nm // 2

    y_W = (
                  np.arange(Nw) - ic_W
          ) * dx

    y_MC = (
                   np.arange(Nm) - ic_MC
           ) * dx

    gamma_W = (
            np.abs(m2_W_last[ic_W, :])
            /
            (
                    np.abs(
                        m2_W_last[ic_W, ic_W]
                    )
                    + 1e-30
            )
    )

    gamma_MC = (
            np.abs(m2_MC_final[ic_MC, :])
            /
            (
                    np.abs(
                        m2_MC_final[ic_MC, ic_MC]
                    )
                    + 1e-30
            )
    )

    # Avoid apodisation boundaries
    r_phys = 0.75 * (Nx // 2) * dx

    mask_W = np.abs(y_W) < r_phys
    mask_MC = np.abs(y_MC) < r_phys

    plt.figure(figsize=(9, 5))

    plt.plot(
        gamma_MC[mask_MC],
        y_MC[mask_MC],
        'b-',
        lw=2,
        label="Monte-Carlo"
    )

    plt.plot(
        gamma_W[mask_W],
        y_W[mask_W],
        "r--",
        lw=2,
        label="Wigner"
    )

    plt.plot(
        np.abs(gamma_W[mask_W]-gamma_MC[mask_MC]),
        y_W[mask_W],
        ":",
        lw=2,
        label="Difference"
    )


    plt.xlabel(
        r"$y=x_1-x_2$ [m]"
    )

    plt.ylabel(
        r"$|\Gamma(y)|$"
    )

    plt.title(
        f"Central coherence cut at z = {zmax / 1e3:.1f} km"
    )

    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()

    # plt.figure(figsize=(8, 5))
    #
    # plt.plot(
    #     Z / 1e3,
    #     m2_mean,
    #     label="MC"
    # )
    #
    # plt.fill_between(
    #     Z / 1e3,
    #     m2_mean - 2 * m2_sem,
    #     m2_mean + 2 * m2_sem,
    #     alpha=0.25,
    #     label="MC ± 2 SEM"
    # )
    #
    # plt.plot(
    #     Z / 1e3,
    #     m2_W_z,
    #     "--",
    #     label="Wigner"
    # )
    #
    # plt.xlabel("z [km]")
    # plt.ylabel(r"$m^2$ [m$^2$]")
    # plt.grid()
    # plt.legend()
    # plt.show()

    iz = np.argmax(error_m2)

    # plt.figure(figsize=(8, 5))
    #
    # plt.plot(
    #     X_centered,
    #     I_MC[iz],
    #     label="MC"
    # )
    #
    # plt.plot(
    #     X_centered,
    #     I_W[iz],
    #     "--",
    #     label="Wigner"
    # )
    #
    # plt.title(f"z = {Z[iz] / 1e3:.2f} km")
    # plt.grid()
    # plt.legend()
    # plt.show()


    plt.figure()
    plt.plot(Z / 1e3, m2_MC_z, 'b-',label="MC")
    plt.plot(Z / 1e3, m2_W_z, "r--", label="Wigner")
    plt.plot(Z / 1e3, np.abs(m2_W_z-m2_MC_z), ":", label="Difference")
    plt.grid()
    plt.legend()
    plt.show()

    # =============================================================================
    # First order moment
    # =============================================================================
    err_m1 = np.linalg.norm(m1_final-u_det[-1])/np.linalg.norm(m1_final)
    plt.figure(figsize=(8, 5))
    plt.plot(np.abs(m1_final),X_centered,'b-',lw=2,label=r'Monte-Carlo $m_1$')
    plt.plot(np.abs(u_det[-1]),X_centered,'r--',lw=2,label=r'$m_1$')
    plt.plot(np.abs(u_0[-1]),X_centered,':',lw=2,label='Free-space')
    plt.grid()
    plt.legend()
    plt.show()

    # =============================================================================
    # SUMMARY
    # =============================================================================

    print()
    print("============================================================")
    print("SUMMARY")
    print("============================================================")
    print(f"Final m1 error              : {err_m1:.3e}")
    print(f"Final intensity L2 error    : {error_I[-1]:.3e}")
    print(f"Final m² relative error     : {error_m2[-1]:.3e}")
    print(f"Final coherence L2 error    : {coherence_error:.3e}")
    print("Relative L2 error E[u^2] :",err_M2_abs)

    plt.figure(figsize=(8, 5))
    plt.plot(np.abs(M2_MC_final),X_centered,color='blue',label="MC")
    plt.plot(np.abs(M2_PDE_z[-1]),X_centered,'--',color='red',label="Wigner")
    plt.plot(np.abs(M2_PDE_z[-1]-M2_MC_final), X_centered, '--', color='red', label="Difference")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()
    # =============================================================================
    # Post-process = log-amplitude and its std
    # =============================================================================
    print()
    print("============================================================")
    print("Post-processing")
    print("============================================================")
    Chi = np.log(np.abs(m1_MC_each)/(np.abs(u_0[-1])+1e-16))
    m1_Chi = np.mean(Chi,axis=0)
    std_Chi = np.std(Chi,axis=0,ddof=1)

    consistency = I_W - np.abs(u_det) ** 2  # doit être >= 0 partout, par Cauchy-Schwarz
    print("min sur tout z, x :", consistency.min())
    print("à quel iz devient négatif :", np.argmax(np.any(consistency < 0, axis=1)))

    # taux réel utilisé côté Wigner/m2 (mesuré empiriquement)
    power_W = I_W.sum(axis=1)
    rate_W_empirique = -np.log(power_W[-1] / power_W[0]) / zmax

    # taux théorique utilisé pour u_det
    rate_u_det = k0 ** 2 * C0  # cohérent avec exp(-0.5*k0^2*C0*dz) par pas -> pour |u|^2 c'est k0^2*C0

    #print(rate_W_empirique, rate_u_det, rate_W_empirique / rate_u_det)

    V_u_MC_direct = np.var(np.abs(m1_MC_each), axis=0, ddof=1)
    V_u_MC_via_m2 = I_MC[-1] - np.abs(m1_final) ** 2
    print(np.max(np.abs(V_u_MC_direct - V_u_MC_via_m2) / (V_u_MC_direct + 1e-30)))

    m1_Chi_w = np.log(np.abs(u_det[-1])/(np.abs(u_0[-1])+1e-16))
    V_u_W = I_W[-1] - np.abs(u_det[-1]) ** 2
    tmp = V_u_W / (2*np.abs(u_det[-1]) ** 2 + 1e-30)
    V_chi_W = V_u_W / (np.abs(u_det[-1]) ** 2 + 1e-30)

    m1_Chi_w -= tmp

    abs_m1_MC_each = np.abs(m1_MC_each)
    m1_abs = np.mean(abs_m1_MC_each,axis=0)
    v_abs = np.var(abs_m1_MC_each,axis=0,ddof=1)
    E_chi = np.log(m1_abs/(u_0[-1]+1e-16)) - v_abs/(2*m1_abs**2)
    V_chi = v_abs/m1_abs**2

    mu = m1_final

    # E[|u|²]
    I = I_MC[-1]

    # E[u²]
    M2 = M2_MC_final

    C = I - np.abs(mu) ** 2
    P = M2 - mu ** 2
    # =============================================================================
    # SECOND-ORDER STATISTICS : C and P
    # =============================================================================
    #
    # Definitions:
    #
    #   mu = E[u]
    #
    #   C = E[|u-mu|^2]
    #     = E[|u|^2] - |mu|^2
    #
    #   P = E[(u-mu)^2]
    #     = E[u^2] - mu^2
    #
    # C is the Hermitian covariance.
    # P is the anomalous / pseudo-covariance.
    #
    # IMPORTANT:
    # m2_MC_final contains E[u(x1) u*(x2)].
    # Therefore diag(m2_MC_final) = E[|u|^2], NOT E[u^2].
    # E[u^2] is stored separately in M2_MC_final.
    # =============================================================================

    mu_MC = np.mean(m1_MC_each, axis=0)

    du_MC = m1_MC_each - mu_MC[None, :]

    # Direct MC estimates
    C_MC = np.mean(np.abs(du_MC) ** 2, axis=0)
    P_MC = np.mean(du_MC ** 2, axis=0)

    Eabs2_MC = np.mean(np.abs(m1_MC_each) ** 2, axis=0)
    Eu2_MC = np.mean(m1_MC_each ** 2, axis=0)

    # Equivalent formulas
    C_MC_from_moments = Eabs2_MC - np.abs(mu_MC) ** 2
    P_MC_from_moments = Eu2_MC - mu_MC ** 2

    print()
    print("============================================================")
    print("SECOND-ORDER STATISTICS")
    print("============================================================")

    print(
        "Consistency C:",
        np.linalg.norm(C_MC - C_MC_from_moments)
        / (np.linalg.norm(C_MC) + 1e-30)
    )

    print(
        "Consistency P:",
        np.linalg.norm(P_MC - P_MC_from_moments)
        / (np.linalg.norm(P_MC) + 1e-30)
    )

    # =============================================================================
    # PDE quantities
    # =============================================================================

    mu_PDE = u_det[-1]

    Eabs2_PDE = I_W[-1]
    Eu2_PDE = M2_PDE

    C_PDE = Eabs2_PDE - np.abs(mu_PDE) ** 2
    P_PDE = Eu2_PDE - mu_PDE ** 2

    # =============================================================================
    # Direct errors on raw moments
    # =============================================================================

    print()
    print("---- RAW MOMENTS ----")

    err_mu = np.linalg.norm(mu_PDE - mu_MC) / (
            np.linalg.norm(mu_MC) + 1e-30
    )

    err_Eabs2 = np.linalg.norm(Eabs2_PDE - Eabs2_MC) / (
            np.linalg.norm(Eabs2_MC) + 1e-30
    )

    err_Eu2 = np.linalg.norm(Eu2_PDE - Eu2_MC) / (
            np.linalg.norm(Eu2_MC) + 1e-30
    )

    print("mu relative L2 error   :", err_mu)
    print("E|u|² relative L2 error:", err_Eabs2)
    print("Eu² relative L2 error   :", err_Eu2)

    # =============================================================================
    # Errors on C and P
    # =============================================================================

    print()
    print("---- COVARIANCE C ----")

    err_C = np.linalg.norm(C_PDE - C_MC) / (
            np.linalg.norm(C_MC) + 1e-30
    )

    print("C relative L2 error:", err_C)

    print()
    print("---- PSEUDO-COVARIANCE P ----")

    err_P = np.linalg.norm(P_PDE - P_MC) / (
            np.linalg.norm(P_MC) + 1e-30
    )

    print("P relative L2 error:", err_P)

    # =============================================================================
    # Same PDE raw moments, but using MC mean
    #
    # This isolates the effect of the mean error.
    #
    # If mu = mu_MC:
    #
    #   P_PDE_MCmu - P_MC
    #       = Eu2_PDE - Eu2_MC
    #
    # because the mu^2 terms cancel exactly.
    # =============================================================================

    C_PDE_MCmu = Eabs2_PDE - np.abs(mu_MC) ** 2
    P_PDE_MCmu = Eu2_PDE - mu_MC ** 2

    print()
    print("---- USING THE MC MEAN ----")

    print(
        "C_PDE(mu_MC) / C_MC:",
        np.median(
            C_PDE_MCmu / (C_MC + 1e-30)
        )
    )

    print(
        "|P_PDE(mu_MC)| / |P_MC|:",
        np.median(
            np.abs(P_PDE_MCmu)
            / (np.abs(P_MC) + 1e-30)
        )
    )

    err_P_MCmu = np.linalg.norm(P_PDE_MCmu - P_MC) / (
            np.linalg.norm(P_MC) + 1e-30
    )

    print(
        "P relative L2 error using MC mean:",
        err_P_MCmu
    )

    # =============================================================================
    # CONDITIONING OF P
    #
    # P = Eu² - mu²
    #
    # Both terms can be O(1), while P itself can be much smaller.
    # Therefore recovering P is a subtraction/cancellation problem.
    #
    # A simple conditioning indicator is:
    #
    #   kappa_P = (||Eu²|| + ||mu²||) / ||P||
    #
    # =============================================================================

    norm_Eu2 = np.linalg.norm(Eu2_MC)
    norm_mu2 = np.linalg.norm(mu_MC ** 2)
    norm_P = np.linalg.norm(P_MC)

    conditioning_P = (
                             norm_Eu2 + norm_mu2
                     ) / (norm_P + 1e-30)

    # print()
    # print("---- CONDITIONING OF P ----")
    #
    # print("||Eu²|| :", norm_Eu2)
    # print("||mu²|| :", norm_mu2)
    # print("||P||   :", norm_P)
    #
    # print(
    #     "conditioning P ≈",
    #     conditioning_P
    # )

    # =============================================================================
    # CONDITIONING POINT-BY-POINT
    # =============================================================================

    conditioning_P_x = (
                               np.abs(Eu2_MC) + np.abs(mu_MC ** 2)
                       ) / (
                               np.abs(P_MC) + 1e-30
                       )

    # print(
    #     "median pointwise conditioning P:",
    #     np.median(conditioning_P_x)
    # )
    #
    # print(
    #     "90th percentile conditioning P:",
    #     np.percentile(conditioning_P_x, 90)
    # )
    #
    # print(
    #     "max conditioning P:",
    #     np.max(conditioning_P_x)
    # )

    # =============================================================================
    # ABSOLUTE ERROR ON Eu² COMPARED TO P
    #
    # This is the most important diagnostic:
    #
    #   |Eu²_PDE - Eu²_MC| / |P_MC|
    #
    # Even a tiny relative error on Eu² can be large compared with P.
    # =============================================================================

    abs_err_Eu2 = np.abs(Eu2_PDE - Eu2_MC)

    ratio_error_to_P = (
            abs_err_Eu2
            / (np.abs(P_MC) + 1e-30)
    )

    # print()
    # print("---- Eu² ERROR COMPARED TO P ----")
    #
    # print(
    #     "median |Eu²_PDE-Eu²_MC| / |P_MC|:",
    #     np.median(ratio_error_to_P)
    # )
    #
    # print(
    #     "90th percentile:",
    #     np.percentile(ratio_error_to_P, 90)
    # )
    #
    # print(
    #     "max:",
    #     np.max(ratio_error_to_P)
    # )

    # =============================================================================
    # DECOMPOSITION OF P ERROR
    #
    # P_PDE - P_MC =
    #
    #   (Eu²_PDE - Eu²_MC)
    #   -
    #   (mu_PDE² - mu_MC²)
    #
    # This tells us whether the error comes mainly from Eu²
    # or from the mean.
    # =============================================================================

    err_Eu2_complex = Eu2_PDE - Eu2_MC
    err_mu2_complex = mu_PDE ** 2 - mu_MC ** 2

    # print()
    # print("---- DECOMPOSITION OF P ERROR ----")
    #
    # print(
    #     "relative error Eu²:",
    #     np.linalg.norm(err_Eu2_complex)
    #     / (np.linalg.norm(Eu2_MC) + 1e-30)
    # )
    #
    # print(
    #     "relative error mu²:",
    #     np.linalg.norm(err_mu2_complex)
    #     / (np.linalg.norm(mu_MC ** 2) + 1e-30)
    # )
    #
    # print(
    #     "||Eu² error|| / ||P_MC||:",
    #     np.linalg.norm(err_Eu2_complex)
    #     / (np.linalg.norm(P_MC) + 1e-30)
    # )
    #
    # print(
    #     "||mu² error|| / ||P_MC||:",
    #     np.linalg.norm(err_mu2_complex)
    #     / (np.linalg.norm(P_MC) + 1e-30)
    # )
    #
    # print(
    #     "||P error|| / ||P_MC||:",
    #     np.linalg.norm(P_PDE - P_MC)
    #     / (np.linalg.norm(P_MC) + 1e-30)
    # )

    # =============================================================================
    # P / C : non-circularity indicator
    # =============================================================================

    ratio_P_C_MC = np.abs(P_MC) / (
            C_MC + 1e-30
    )

    ratio_P_C_PDE = np.abs(P_PDE) / (
            C_PDE + 1e-30
    )

    print()
    print("---- NON-CIRCULARITY ----")

    print(
        "median |P_MC| / C_MC:",
        np.median(ratio_P_C_MC)
    )

    print(
        "median |P_PDE| / C_PDE:",
        np.median(ratio_P_C_PDE)
    )

    # =============================================================================
    # PHASE-ALIGNED P CONTRIBUTION TO Var(|u|)
    #
    # Var(|u|) ≈ 1/2 [
    #       C + Re( (mu*)²/|mu|² P )
    # ]
    #
    # The second term is the contribution from the anomalous moment.
    # =============================================================================

    phase_P_MC = np.real(
        np.conj(mu_MC) ** 2
        * P_MC
        / (np.abs(mu_MC) ** 2 + 1e-30)
    )

    V_abs_MC_approx = 0.5 * (
            C_MC + phase_P_MC
    )

    V_abs_MC_direct = np.var(
        np.abs(m1_MC_each),
        axis=0,
        ddof=1
    )

    print()
    print("---- VAR(|u|) ----")

    print(
        "median Var(|u|) approx / MC:",
        np.median(
            V_abs_MC_approx
            / (V_abs_MC_direct + 1e-30)
        )
    )

    print(
        "median C/(2 Var(|u|)_MC):",
        np.median(
            (0.5 * C_MC)
            / (V_abs_MC_direct + 1e-30)
        )
    )

    print(
        "median P contribution / Var(|u|):",
        np.median(
            0.5 * phase_P_MC
            / (V_abs_MC_direct + 1e-30)
        )
    )

    # =============================================================================
    # VAR(log |u|)
    # =============================================================================

    V_chi_from_CP = (
            V_abs_MC_approx
            / (np.mean(np.abs(m1_MC_each), axis=0) ** 2 + 1e-30)
    )

    V_chi_direct = np.var(
        Chi,
        axis=0,
        ddof=1
    )

    print()
    print("---- VAR(log |u|) ----")

    print(
        "median Var(chi) delta / MC:",
        np.median(
            V_chi_from_CP
            / (V_chi_direct + 1e-30)
        )
    )

    print(
        "median Var(chi) MC:",
        np.median(V_chi_direct)
    )

    # print(
    #     "median Var(chi) from C only:",
    #     np.median(
    #         0.5 * C_MC
    #         / (
    #                 np.mean(np.abs(m1_MC_each), axis=0) ** 2
    #                 + 1e-30
    #         )
    #     )
    # )

    # =============================================================================
    # TEST : SENSITIVITY / WEAK-FLUCTUATION REGIME
    # =============================================================================
    #
    # In the weak-fluctuation regime:
    #
    #       C      ~ Cn2
    #       |P|    ~ Cn2
    #       Var(chi) ~ Cn2
    #
    # Increasing Cn2 should therefore make C and P larger relative
    # to numerical errors and improve the conditioning of P.
    #
    # This block only reports the current fluctuation level.
    # =============================================================================

    print()
    print("============================================================")
    print("FLUCTUATION LEVEL")
    print("============================================================")

    mean_power = np.mean(Eabs2_MC)

    rel_C = np.median(
        C_MC / (np.abs(mu_MC)**2 + 1e-30)
    )

    rel_P = np.median(
        np.abs(P_MC) / (np.abs(mu_MC)**2 + 1e-30)
    )

    rel_Vabs = np.median(
        V_abs_MC_direct / (np.abs(mu_MC)**2 + 1e-30)
    )

    print("median C / |mu|²        :", rel_C)
    print("median |P| / |mu|²      :", rel_P)
    print("median Var(|u|)/|mu|²   :", rel_Vabs)
    print("median |P|/C            :", np.median(ratio_P_C_MC))

    # =============================================================================
    # P CONDITIONING PLOT
    # =============================================================================

    # plt.figure(figsize=(9, 5))
    #
    # plt.semilogy(
    #     X_centered,
    #     conditioning_P_x,
    #     lw=2
    # )
    #
    # plt.xlabel("x [m]")
    # plt.ylabel(
    #     r"$(|E[u^2]|+|\mu^2|)/|P|$"
    # )
    #
    # plt.title("Pointwise conditioning of pseudo-covariance P")
    #
    # plt.grid()
    # plt.tight_layout()
    # plt.show()

    # =============================================================================
    # P MAGNITUDE VS RAW MOMENT ERROR
    # =============================================================================

    # plt.figure(figsize=(9, 5))
    #
    # plt.semilogy(
    #     X_centered,
    #     np.abs(P_MC),
    #     lw=2,
    #     label=r"$|P_{MC}|$"
    # )
    #
    # plt.semilogy(
    #     X_centered,
    #     np.abs(Eu2_PDE - Eu2_MC),
    #     "--",
    #     lw=2,
    #     label=r"$|E[u^2]_{PDE}-E[u^2]_{MC}|$"
    # )
    #
    # plt.xlabel("x [m]")
    # plt.ylabel("Magnitude")
    #
    # plt.title(
    #     r"Pseudo-covariance versus $E[u^2]$ numerical error"
    # )
    #
    # plt.grid()
    # plt.legend()
    # plt.tight_layout()
    # plt.show()

    # ============================================================
    # LOG-AMPLITUDE CHI A LA DERNIERE ITERATION
    # ============================================================

    # Référence : amplitude du champ sans turbulence à la sortie
    u_ref = u_0[-1]

    # ------------------------------------------------------------
    # 1) MC direct
    # ------------------------------------------------------------
    Chi_MC = np.log(
        np.abs(m1_MC_each) / (np.abs(u_ref)[None, :] + 1e-30)
    )

    mChi_MC = np.mean(Chi_MC, axis=0)
    VChi_MC = np.var(Chi_MC, axis=0, ddof=1)
    stdChi_MC = np.sqrt(VChi_MC)

    # ------------------------------------------------------------
    # 2) Delta method complet avec C et P
    #
    # Var(|u|) ≈ 1/2 [ C +
    #                  Re( (mu*)^2 P / |mu|^2 ) ]
    #
    # E[log |u|] ≈ log(E|u|) - Var(|u|)/(2 E|u|^2)
    # ------------------------------------------------------------

    mu = mu_PDE
    C = C_PDE
    P = P_PDE

    abs_mu = np.abs(mu)

    # E|u| au second ordre
    phase_P = np.real(
        np.conj(mu) ** 2 * P /
        (abs_mu ** 2 + 1e-30)
    )

    Eabs_PDE = (
            abs_mu
            + C / (4 * abs_mu + 1e-30)
            - phase_P / (4 * abs_mu + 1e-30)
    )

    # Var(|u|)
    Vabs_PDE = 0.5 * (C + phase_P)

    # Delta method pour log-amplitude
    mChi_PDE = (
            np.log(Eabs_PDE / (np.abs(u_ref) + 1e-30))
            - Vabs_PDE / (2 * Eabs_PDE ** 2 + 1e-30)
    )

    VChi_PDE = Vabs_PDE / (Eabs_PDE ** 2 + 1e-30)
    stdChi_PDE = np.sqrt(np.maximum(VChi_PDE, 0))

    # ------------------------------------------------------------
    # 3) Version C seulement, pour montrer l'apport de P
    # ------------------------------------------------------------

    Vabs_Conly = 0.5 * C

    Eabs_Conly = (
            abs_mu
            + C / (4 * abs_mu + 1e-30)
    )

    mChi_Conly = (
            np.log(Eabs_Conly / (np.abs(u_ref) + 1e-30))
            - Vabs_Conly / (2 * Eabs_Conly ** 2 + 1e-30)
    )

    VChi_Conly = Vabs_Conly / (Eabs_Conly ** 2 + 1e-30)
    stdChi_Conly = np.sqrt(np.maximum(VChi_Conly, 0))

    # ============================================================
    # 4) Comparaisons numériques
    # ============================================================

    print("\n============================================================")
    print("LOG-AMPLITUDE CHI")
    print("============================================================")

    print(
        "Relative L2 error mean Chi (C+P) : ",
        np.linalg.norm(mChi_PDE - mChi_MC)
        / (np.linalg.norm(mChi_MC) + 1e-30)
    )

    print(
        "Relative L2 error Var Chi (C+P) : ",
        np.linalg.norm(VChi_PDE - VChi_MC)
        / (np.linalg.norm(VChi_MC) + 1e-30)
    )

    print(
        "Median std Chi PDE / MC : ",
        np.median(stdChi_PDE / (stdChi_MC + 1e-30))
    )

    print(
        "Median Var Chi PDE / MC : ",
        np.median(VChi_PDE / (VChi_MC + 1e-30))
    )

    # ============================================================
    # 5) Tracé à la dernière itération
    # ============================================================

    plt.figure(figsize=(10, 5))

    plt.plot(
        mChi_MC,
        X,
        'b-',
        label=r"MC : $\mathbb{E}[\chi]$"
    )

    plt.plot(
        mChi_PDE,
        X,
        "r--",
        label=r"Delta method"
    )


    plt.xlabel("x (m)")
    plt.ylabel(r"$\mathbb{E}[\chi]$")
    plt.title(
        rf"Mean log-amplitude at $z={zmax / 1000:.2f}$ km"
    )

    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ============================================================
    # 6) Variance / écart-type de chi
    # ============================================================

    plt.figure(figsize=(10, 5))

    plt.plot(
        stdChi_MC,
        X,
        'b-',
        label=r"MC : $\sigma_\chi$"
    )

    plt.plot(
        stdChi_PDE,
        X,
        "r--",
        label=r"Delta method"
    )

    # plt.plot(
    #     X,
    #     stdChi_Conly,
    #     ":",
    #     label=r"Delta method $C$ seul"
    # )

    plt.xlabel("x (m)")
    plt.ylabel(r"$\sigma_\chi$")
    plt.title(
        rf"Log-amplitude standard deviation at $z={zmax / 1000:.2f}$ km"
    )

    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))

    plt.plot(
        mChi_MC,
        X,
        'b-',
        label=r"MC : $\mathbb{E}[\chi]$"
    )

    plt.plot(
        mChi_PDE,
        X,
        "r--",
        label=r"Delta method"
    )

    plt.fill_betweenx(X,mChi_PDE-stdChi_PDE,mChi_PDE+std_Chi,color='red',alpha=0.3)
    plt.plot(mChi_MC-stdChi_MC,X,'b-',alpha=0.2)
    plt.plot(mChi_MC+stdChi_MC,X,'b-',alpha=0.2)
    plt.xlabel("x (m)")
    plt.ylabel(r"$\mathbb{E}[\chi]$")
    plt.title(
        rf"Mean log-amplitude at $z={zmax / 1000:.2f}$ km"
    )

    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()
