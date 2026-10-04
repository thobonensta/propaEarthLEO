import numpy as np
import matplotlib
for backend in [ 'MACOSX','Qt5Agg', 'TkAgg', 'Agg']:
    try:
        matplotlib.use(backend, force=True)
        import matplotlib.pyplot as plt

        print(f"Using backend: {matplotlib.get_backend()}")
        break
    except Exception as e:
        print(f"Failed to use backend {backend}: {e}")
import matplotlib.pyplot as plt
from utilsSource.ComplexSourcePoint import CSP
from utilsSSF.propaFreeSpace import propa_FS_narrow_discrete
from utilsSpace.apodisation import PMLEdgesUpDown
from utilsRefraction.GaussianTurbulences import generate_dn_spectral
from utilsSSF.transform import FFT, IFFT

if __name__ == "__main__":
    c = 3e8
    # Simulation parameters
    f = 300e6 # Simulation frequency [Hz]
    wavelength = c/f
    k0 = 2*np.pi/wavelength
    zmax = 4*1e3 # Maximal range for the simulation - to the end of atm here [m]
    xmax = 512 # Maximal range around the centered ray for the simulation [m]
    # Source parameters
    zs = - 50 # position of the source in x [m]
    xs = xmax/2 # position of the source in z from the ground [m]
    w0 = 10*wavelength # width of the CSP
    # Discretization
    dz = 50*wavelength
    dx = wavelength/2
    Nx = int(xmax/dx)
    Nz = int(zmax/dz)
    Napo = int(Nx)
    X = np.linspace(0, xmax, Nx)
    Z = np.linspace(0, zmax, Nz)
    x0, theta0 = xs, 10
    z0 = 0

    ##################################################################################################
    ######                           SOURCE                                                        ###
    ##################################################################################################
    print('\n===== Create the CSP source=====')
    u, norm1 = CSP(zs,xs,w0,0,k0,dx,Nx)
    # ==========================================================
    # VALIDATION OF FIRST-ORDER MOMENT IN RANDOM MEDIA
    # ==========================================================
    print("\n===== RANDOM MEDIA TEST : MEAN FIELD =====")

    # ---- parameters of turbulence ----
    sigma_list = [1e-7,1e-6, 5e-6, 1e-5]  # variance of refractive index fluctuations (comparison)
    lc =  100 * wavelength  # correlation length (weak scattering case 3*wavelength) 100*wavelength (test)
    MC = [100,500,1500,3000]  # Monte-Carlo realizations (increase for comparison)
    # storage of power decay
    power_MC = []
    power_det = []

    # Initial field (no tilt to simplify analysis)
    u_init = np.zeros(Napo + Nx + Napo, dtype=complex)
    u_init[Napo:-Napo] = u

    # diffraction propagator already defined as P
    P = propa_FS_narrow_discrete(k0, dz, dx, Nx + Napo + Napo)
    A = PMLEdgesUpDown(dz, Nx, Napo, slope=0.8)
    for i,sigma2 in enumerate(sigma_list):

        print("Running sigma^2 =", sigma2)

        # =============================
        # Monte-Carlo simulation
        # =============================
        u_mean = np.zeros((Nz, Nx), dtype=complex)

        for mc in range(MC[i]):
            ux = u_init.copy()

            for iz in range(Nz):
                # ---- diffraction ----
                U = FFT(ux)
                ux = IFFT(P * U)



                # ---- random phase screen ----
                dn = generate_dn_spectral(Nx+2*Napo, dz,dx, sigma2, lc)
                ux *= np.exp(-1j * k0 * dn *dz )  # L = exp(-i k0 δn/2 * dx)

                # ---- apodisation ----
                ux *= A

                u_mean[iz] += ux[Napo:-Napo]

        u_mean /= MC[i]

        # coherent power Monte-Carlo
        P_MC = np.sum(np.abs(u_mean) ** 2, axis=1)
        power_MC.append(P_MC)

        # =============================
        # Deterministic moment equation
        # =============================
        ux = u_init.copy()
        u_det = np.zeros((Nz, Nx), dtype=complex)

        for iz in range(Nz):
            U = FFT(ux)
            ux = IFFT(P * U)
            ux *= np.exp(-0.5 * k0 ** 2 * sigma2 * dz)  # ONLY damping
            ux *= A
            u_det[iz] = ux[Napo:-Napo]

        P_det = np.sum(np.abs(u_det) ** 2, axis=1)
        power_det.append(P_det)

    # ==========================================================
    # PLOT : exponential decay validation
    # ==========================================================
    plt.figure(figsize=(9, 7))
    # theoretical law
    z_axis = Z
    theory_1 = np.exp(-k0 ** 2 * sigma_list[0] * z_axis)
    theory_2 = np.exp(-k0 ** 2 * sigma_list[1] * z_axis)
    theory_3 = np.exp(-k0 ** 2 * sigma_list[2] * z_axis)
    theory_4 = np.exp(-k0 ** 2 * sigma_list[3] * z_axis)

    plt.semilogy(z_axis, theory_1, 'k-', linewidth=2, label=fr'reference $\sigma^2={sigma_list[0]}$')
    plt.semilogy(z_axis, theory_2, 'k-', linewidth=2, label=fr'reference $\sigma^2={sigma_list[1]}$')
    plt.semilogy(z_axis, theory_3, 'k-', linewidth=2, label=fr'reference $\sigma^2={sigma_list[2]}$')
    plt.semilogy(z_axis, theory_4, 'k-', linewidth=2, label=fr'reference $\sigma^2={sigma_list[3]}$')

    for i, sigma2 in enumerate(sigma_list):


        plt.semilogy(z_axis, power_MC[i] / power_MC[i][0], '-',
                     label=f"MC ({MC[i]} samples) σ²={sigma2}",linewidth=2)

        plt.semilogy(z_axis, power_det[i] / power_det[i][0], '--',
                     label=f"Moment eq σ²={sigma2}",linewidth=2)



    plt.xlabel("Distance (m)")
    plt.ylabel("Mean power")
    plt.legend()
    plt.grid(True)
    plt.show()

    # ==========================================================
    # FIELD COMPARISON IN dB (largest variance)
    # ==========================================================
    print("\nPlotting mean field comparison (largest sigma)")

    sigma2 = sigma_list[-1]

    # récupérer les derniers champs calculés dans la boucle
    u_mc_db = 20 * np.log10(np.abs(u_mean) + 1e-15)
    u_det_db = 20 * np.log10(np.abs(u_det) + 1e-15)

    vmax = np.max(u_mc_db)
    vmin = vmax - 40

    X_centered = X - X[Nx // 2]
    X_plot = X_centered[np.newaxis, :]
    Z_plot = Z[:, np.newaxis]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    im1 = ax1.pcolormesh(X_plot, Z_plot, u_mc_db,
                         shading='nearest', cmap='jet',
                         vmin=vmin, vmax=vmax)
    ax1.set_title("Monte-Carlo mean field")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("z (m)")
    fig.colorbar(im1, ax=ax1)

    im2 = ax2.pcolormesh(X_plot, Z_plot, u_det_db,
                         shading='nearest', cmap='jet',
                         vmin=vmin, vmax=vmax)
    ax2.set_title("White-noise PWE (moment equation)")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("z (m)")
    fig.colorbar(im2, ax=ax2)

    plt.suptitle(r"Mean field comparison in random media ($\sigma^2 = 10^{-5}$)")
    plt.tight_layout()
    plt.show()
