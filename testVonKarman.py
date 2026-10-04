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
from utilsRefraction.GaussianTurbulences import generate_dn_spectral
from utilsSSF.transform import FFT, IFFT
from propa_wigner_ssf import (compute_W_initial
                               , build_wigner_transport_propagator, build_apodisation_W,
                               apply_apodisation_W, step_wigner,
                               wigner_to_m2_physical, build_C_tilde, build_C_tilde_vonKarman)
from utilsRandomSplitStep.WignerRandomOperators import build_wigner_collision_screen

c = 3e8
f = 300e6
wavelength = c / f
k0 = 2 * np.pi / wavelength

zmax = 10e3
xmax = 512.0
zs   = -50.0
xs   = xmax / 2
w0   = 20 * wavelength

dz   = 200 * wavelength
dx   = wavelength / 2
Nx   = int(xmax / dx)
Nz   = int(zmax / dz)
Napo = int(Nx)//2
Ntot = Nx + 2 * Napo   # padded grid size

X = np.linspace(0, xmax, Nx)
Z = np.linspace(0, zmax, Nz)
print(Z)
X_centered = X - X[Nx // 2]
# =============================================================================
# VON KARMAN TURBULENCE
# =============================================================================
def generate_dn_vonKarman_spectral(
    Ntot,
    dz,
    dx,
    Cn2,
    L0
):

    kx = 2 * np.pi * np.fft.rfftfreq(
        Ntot,
        d=dx
    )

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

    amp = np.sqrt(
        S * dkappa / (2 * np.pi)
    )

    dn = Ntot * np.fft.irfft(
        amp * noise,
        n=Ntot
    )

    return dn


# =============================================================================
# TURBULENCE PARAMETERS
# =============================================================================
Cn2 = 1e-13
L0 = 5.0

N_MC = 1000

print("===== TURBULENCE =====")
print(f"Cn2    = {Cn2:.3e} m^(-2/3)")
print(f"L0     = {L0:.1f} m")
print(f"N_MC   = {N_MC}")
print()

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

P_diff = propa_FS_narrow(
    k0,
    dz,
    dx,
    Ntot
)

A_full = PMLEdgesUpDown(
    dz,
    Nx,
    Napo,
    slope=0.8
)


# =============================================================================
# MONTE-CARLO
#
# We keep:
#   I_MC(z,x)
#   m2_MC_final(x1,x2)
#
# but NOT m2_MC(z,x1,x2) for every z.
# =============================================================================
print()
print(f"===== Monte-Carlo ({N_MC} runs) =====")

I_MC = np.zeros(
    (Nz, Nx),
    dtype=np.float64
)

m2_MC_final = np.zeros(
    (Nx, Nx),
    dtype=np.complex128
)

m2_MC_each = np.zeros((N_MC, Nz))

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
        # Turbulence screen
        # ------------------------------------------------------------
        dn = generate_dn_vonKarman_spectral(
            Ntot,
            dz,
            dx,
            Cn2,
            L0
        )

        ux *= np.exp(
            -1j * k0 * dn * dz
        )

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
        I_MC[iz] += np.abs(field)**2

        I = np.abs(field) ** 2

        power = np.sum(I)
        xmean = np.sum(X_centered * I) / power

        m2 = np.sum(
            (X_centered - xmean) ** 2 * I
        ) / power

        m2_MC_each[mc, iz] = m2

        # ------------------------------------------------------------
        # Full coherence ONLY at final z
        # ------------------------------------------------------------
        if iz == Nz - 1:

            m2_MC_final += np.outer(
                field,
                np.conj(field)
            )


I_MC /= N_MC
m2_MC_final /= N_MC

m2_mean = np.mean(m2_MC_each, axis=0)
m2_std  = np.std(m2_MC_each, axis=0, ddof=1)

m2_sem = m2_std / np.sqrt(N_MC)

print("  Done.")


# =============================================================================
# WIGNER
# =============================================================================
print()
print("===== WIGNER SSF =====")


# -----------------------------------------------------------------------------
# Reference Von Karman spectrum
# -----------------------------------------------------------------------------
def vk_reference(k, Cn2, L0):

    kappa0 = 2 * np.pi / L0

    return (
        (6 * np.pi / 5)
        * 0.033
        * Cn2
        * (k**2 + kappa0**2)**(-5 / 6)
    )


# -----------------------------------------------------------------------------
# Wigner spectrum
# -----------------------------------------------------------------------------
C_tilde = build_C_tilde_vonKarman(
    Cn2,
    L0,
    Ntot,
    dx
)


# -----------------------------------------------------------------------------
# Numerical checks
# -----------------------------------------------------------------------------
k = np.fft.fftfreq(
    Ntot,
    d=dx / (2 * np.pi)
)

Ctilde_reference = 0.5 * vk_reference(
    k / 2,
    Cn2,
    L0
)

spectral_error = np.max(
    np.abs(C_tilde - Ctilde_reference)
    / np.abs(Ctilde_reference)
)

print(
    "relative spectral error =",
    spectral_error
)


# Check inverse/forward FFT convention
S = vk_reference(
    k,
    Cn2,
    L0
)

C = np.fft.ifft(S) / dx

S_back = np.fft.fft(C) * dx

fft_error = np.max(
    np.abs(S_back - S)
    / np.abs(S)
)

print(
    "FFT round-trip error =",
    fft_error
)


# Check C_W(y) = C(2y)
S_W = 0.5 * vk_reference(
    k / 2,
    Cn2,
    L0
)

C_W = np.fft.ifft(S_W) / dx

C_physical = np.fft.ifft(S) / dx

m_test = np.arange(Ntot // 4)

coherence_scaling_error = np.max(
    np.abs(
        C_W[m_test].real
        - C_physical[2 * m_test].real
    )
)

print(
    "C_W(y) - C(2y) max error =",
    coherence_scaling_error
)


# -----------------------------------------------------------------------------
# Wigner operators
# -----------------------------------------------------------------------------
P_tr = build_wigner_transport_propagator(
    k0=k0,
    kappa=0.0,
    dz=dz,
    dx=dx,
    Ntot=Ntot
)

P_col = build_wigner_collision_screen(
    k0,
    dz,
    dx,
    C_tilde
)

A_screen = build_apodisation_W(
    A_full,
    Ntot
)


# -----------------------------------------------------------------------------
# Initial Wigner function
# -----------------------------------------------------------------------------
W = compute_W_initial(
    u_padded,
    dx
)

# Initial intensity consistency check
m2_xy_init = np.fft.ifft(
    W,
    axis=1
) / dx

I_init = np.real(
    m2_xy_init[Napo:-Napo, 0]
)

print(
    "initial Wigner intensity error =",
    np.max(
        np.abs(
            I_init - np.abs(u)**2
        )
    )
)


# -----------------------------------------------------------------------------
# Wigner propagation
# -----------------------------------------------------------------------------
I_W = np.zeros(
    (Nz, Nx),
    dtype=np.float64
)

m2_W_last = None


for iz in range(Nz):

    # Collision + transport
    W = step_wigner(
        W,
        P_tr,
        P_col
    )

    # Apodisation
    W = apply_apodisation_W(
        W,
        A_screen,
        dx
    )

    # ------------------------------------------------------------
    # Intensity
    # ------------------------------------------------------------
    m2_xy = np.fft.ifft(
        W,
        axis=1
    ) / dx

    I_W[iz] = np.real(
        m2_xy[Napo:-Napo, 0]
    )

    # ------------------------------------------------------------
    # Full coherence ONLY at final z
    # ------------------------------------------------------------
    if iz == Nz - 1:

        m2_W_last = wigner_to_m2_physical(
            W,
            dx,
            Napo
        )


print("  Done.")


# =============================================================================
# SECOND MOMENT m²(z)
# =============================================================================
def compute_m2_x(I, X):

    power = np.sum(I)

    if power <= 0:
        return np.nan

    x_mean = np.sum(X * I) / power

    return np.sum(
        (X - x_mean)**2 * I
    ) / power

def compute_m2_x_threshold(I, X, threshold=1e-8):
    """
    m² en ignorant les intensités extrêmement faibles.
    """

    Imax = np.max(I)

    mask = I > threshold * Imax

    I_use = np.where(mask, I, 0.0)

    power = I_use.sum()

    if power <= 0:
        return np.nan

    xmean = np.sum(X * I_use) / power

    return np.sum(
        (X - xmean)**2 * I_use
    ) / power

m2_MC_z = np.array([
    compute_m2_x_threshold(I_MC[iz], X_centered,1e-6)
    for iz in range(Nz)
])

m2_W_z = np.array([
    compute_m2_x_threshold(I_W[iz], X_centered,1e-6)
    for iz in range(Nz)
])


# =============================================================================
# ERROR METRICS
# =============================================================================

error_I = np.zeros(Nz)

for iz in range(Nz):

    error_I[iz] = (
        np.linalg.norm(
            I_W[iz] - I_MC[iz]
        )
        /
        np.linalg.norm(
            I_MC[iz]
        )
    )


error_m2 = np.abs(
    m2_W_z - m2_MC_z
)/np.max(np.abs(m2_MC_z)+1e-16)

print()
print("============================================================")
print("FINAL RESULTS")
print("============================================================")

print(
    "Final intensity relative L2 error =",
    error_I[-1]
)

print(
    "Final m² MC     =",
    m2_MC_z[-1]
)

print(
    "Final m² Wigner =",
    m2_W_z[-1]
)

print(
    "Final m² relative error =",
    error_m2[-1]
)


# =============================================================================
# PLOT 1 — FINAL INTENSITY
# =============================================================================
d_MC = I_MC[-1].copy()
d_W = I_W[-1].copy()

d_MC /= d_MC.max() + 1e-30
d_W /= d_W.max() + 1e-30

plt.figure(figsize=(9, 5))

plt.plot(
    X_centered,
    d_MC,
    lw=2,
    label="Monte-Carlo ⟨|u|²⟩"
)

plt.plot(
    X_centered,
    d_W,
    "--",
    lw=2,
    label="Wigner"
)

plt.plot(
    X_centered,
    np.abs(d_W - d_MC),
    ":",
    lw=2,
    label="|Wigner − MC|"
)

plt.xlabel("x [m]")
plt.ylabel("Normalised intensity")
plt.title(
    f"Intensity at z = {zmax/1e3:.1f} km"
)

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


# =============================================================================
# PLOT 2 — SECOND MOMENT
# =============================================================================
plt.figure(figsize=(8, 5))

plt.plot(
    Z / 1e3,
    m2_MC_z,
    lw=2,
    label="Monte-Carlo"
)

plt.plot(
    Z / 1e3,
    m2_W_z,
    "--",
    lw=2,
    label="Wigner"
)

plt.xlabel("z [km]")
plt.ylabel(r"$m^2$ [m$^2$]")
plt.title(r"Beam second moment $m^2(z)$")

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


# =============================================================================
# PLOT 3 — INTENSITY ERROR
# =============================================================================
plt.figure(figsize=(8, 5))

plt.plot(
    Z / 1e3,
    error_I,
    lw=2
)

plt.xlabel("z [km]")
plt.ylabel(r"$\|I_W-I_{MC}\|_2/\|I_{MC}\|_2$")
plt.title("Relative intensity error")

plt.grid()
plt.tight_layout()
plt.show()


# =============================================================================
# PLOT 4 — m² ERROR
# =============================================================================
plt.figure(figsize=(8, 5))

plt.plot(
    Z / 1e3,
    error_m2,
    lw=2
)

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

vmax = max(
    abs_m2_MC.max(),
    abs_m2_W.max()
)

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
    r"$|m_2(x_1,x_2)|$ — Monte-Carlo"
)

ax1.set_xlabel(r"$x_1$ [m]")
ax1.set_ylabel(r"$x_2$ [m]")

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
    r"$|m_2(x_1,x_2)|$ — Wigner"
)

ax2.set_xlabel(r"$x_1$ [m]")
ax2.set_ylabel(r"$x_2$ [m]")

fig.colorbar(
    im2,
    ax=ax2
)

plt.suptitle(
    f"Coherence at z = {zmax/1e3:.1f} km"
)

plt.tight_layout()
plt.show()


# =============================================================================
# COHERENCE ERROR
# =============================================================================
coherence_error = (
    np.linalg.norm(
        m2_W_last - m2_MC_final
    )
    /
    np.linalg.norm(
        m2_MC_final
    )
)

print(
    "Final coherence relative L2 error =",
    coherence_error
)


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
    cmap="jet"
)

plt.xlabel(r"$x_1$ [m]")
plt.ylabel(r"$x_2$ [m]")
plt.title(
    r"$|m_2^{Wigner}-m_2^{MC}|$"
)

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
    y_MC[mask_MC],
    gamma_MC[mask_MC],
    lw=2,
    label="Monte-Carlo"
)

plt.plot(
    y_W[mask_W],
    gamma_W[mask_W],
    "--",
    lw=2,
    label="Wigner"
)

plt.xlabel(
    r"$y=x_1-x_2$ [m]"
)

plt.ylabel(
    r"$|\Gamma(y)|$"
)

plt.title(
    f"Central coherence cut at z = {zmax/1e3:.1f} km"
)

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


plt.figure(figsize=(8,5))

plt.plot(
    Z/1e3,
    m2_mean,
    label="MC"
)

plt.fill_between(
    Z/1e3,
    m2_mean - 2*m2_sem,
    m2_mean + 2*m2_sem,
    alpha=0.25,
    label="MC ± 2 SEM"
)

plt.plot(
    Z/1e3,
    m2_W_z,
    "--",
    label="Wigner"
)

plt.xlabel("z [km]")
plt.ylabel(r"$m^2$ [m$^2$]")
plt.grid()
plt.legend()
plt.show()

iz = np.argmax(error_m2)

plt.figure(figsize=(8,5))

plt.plot(
    X_centered,
    I_MC[iz],
    label="MC"
)

plt.plot(
    X_centered,
    I_W[iz],
    "--",
    label="Wigner"
)


plt.title(f"z = {Z[iz]/1e3:.2f} km")
plt.grid()
plt.legend()
plt.show()

plt.figure()
plt.plot(Z/1e3, m2_MC_z, label="MC")
plt.plot(Z/1e3, m2_W_z, "--", label="Wigner")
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
print(f"Spectral error              : {spectral_error:.3e}")
print(f"FFT round-trip error        : {fft_error:.3e}")
print(f"C(2y) consistency error     : {coherence_scaling_error:.3e}")
print(f"Initial Wigner error        : "
      f"{np.max(np.abs(I_init - np.abs(u)**2)):.3e}")
print(f"Final intensity L2 error    : {error_I[-1]:.3e}")
print(f"Final m² relative error     : {error_m2[-1]:.3e}")
print(f"Final coherence L2 error    : {coherence_error:.3e}")
kx_field_nyquist = np.pi / dx                 # Nyquist du champ (MC)
K_wigner_nyquist  = np.pi / dx                 # Nyquist natif de la grille K
k_phys_resolved   = K_wigner_nyquist / 2       # Nyquist physique réel du Wigner

print("k0                    =", k0)
print("Nyquist champ (MC)    =", kx_field_nyquist)
print("Nyquist physique W    =", k_phys_resolved)
print("ratio                 =", k_phys_resolved / k0)