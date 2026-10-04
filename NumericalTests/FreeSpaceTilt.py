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
from utilsSSF.FollowTheRaySSF import FollowTheRaySSF
from utilsSource.ComplexSourcePoint import CSP
from utilsSSF.SSF import naDSSF

if __name__ == "__main__":
    ##################################################################################################
    ######                           INPUTS                                                        ###
    ##################################################################################################
    c = 3e8
    # Simulation parameters
    f = 300e6 # Simulation frequency [Hz]
    wavelength = c/f
    k0 = 2*np.pi/wavelength
    zmax = 2*1e3 # Maximal range for the simulation - to the end of atm here [m]
    xmax = 512 # Maximal range around the centered ray for the simulation [m]
    # Source parameters
    zs = - 50 # position of the source in x [m]
    xs = xmax/2 # position of the source in z from the ground [m]
    w0 = 10*wavelength # width of the CSP
    # Discretization
    dz = 10*wavelength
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
    theta0_rad = np.deg2rad(theta0)
    kx_tilt = k0 * np.sin(theta0_rad)
    kz_tilt = k0 * np.cos(theta0_rad)

    # tilted version to theta0
    u_tilt = u * np.exp(-1j * kx_tilt * X)
    ##################################################################################################
    ######                           REFRACTION                                                    ###
    ##################################################################################################
    n_grid_0 = np.ones((Nx, Nz))

    ##################################################################################################
    ######                           PROPAGATION                                                   ###
    ##################################################################################################
    print('Standard SSF calculation')
    u0 = np.zeros(Napo + Nx + Napo, dtype='complex')
    u0[Napo:-Napo] = u_tilt
    u_tot = naDSSF(u0,x0,zs,k0,1,1,np.ones((Nz,Napo+Nx+Napo)),dz,dx,Nz,Nx,Nx,Napo,polar='TE',condG='None')


    print('Follow the ray SSF')
    u0 = np.zeros(Napo + Nx + Napo, dtype='complex')
    u0[Napo:-Napo] = u
    u_tot_follow, z_f,z0,x0 = FollowTheRaySSF(u0,z0,x0,theta0,k0,n_grid_0,dz,dx,Nz,Nx,Z,X,Napo,True)


    ##################################################################################################
    ######                           COMPARE                                                       ###
    ##################################################################################################
    print('Comparison with reference')
    u_end, norm2 = CSP(zs, xs, w0, z_f, k0, dx, Nx)
    u_end = norm2/norm1*u_end
    fig, ax = plt.subplots(figsize=(8, 5))
    plt.plot(20*np.log10(np.abs(u_end[:Napo])+1e-10),X,'k--', linewidth=2,label='Reference')
    plt.plot(20*np.log10(np.abs(u_tot_follow[-1,:])+1e-10), X,label='Ray-following SSF')
    plt.plot(20*np.log10(np.abs(u_end[:Napo]-u_tot_follow[-1,:])+1e-10),X,linestyle='--',label='Error')
    plt.legend()
    plt.show()


    # Axis for the standard SSF
    X_centered = X - X[Nx // 2]
    X_shifted_tot = X_centered[np.newaxis, :]  # Pas de décalage, car pas de ray-following
    Z_plot_tot = Z[:, np.newaxis]
    u_db_tot = 20 * np.log10(np.abs(u_tot) + 1e-15)
    vmax = np.max(u_db_tot) + 1
    vmin = vmax - 50

    # Axis for the ray centered domain
    X_shifted_follow = X_centered[np.newaxis, :] + x0[:, np.newaxis]
    Z_plot_follow = Z[:, np.newaxis]
    u_db_follow = 20 * np.log10(np.abs(u_tot_follow) + 1e-15)

    ##################################################################################################
    ######                           MAGNITUDE                                                     ###
    ##################################################################################################
    print('Plot the magnitude')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Sans ray-following
    im1 = ax1.pcolormesh(X_shifted_tot, Z_plot_tot, u_db_tot, shading='nearest', cmap='jet', vmin=vmin, vmax=vmax)
    ax1.set_title("Usual SSF")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("z [m]")
    fig.colorbar(im1, ax=ax1)


    # Avec ray-following
    im2 = ax2.pcolormesh(X_shifted_follow, Z_plot_follow, u_db_follow, shading='nearest', cmap='jet', vmin=vmin,
                         vmax=vmax)
    ax2.plot(x0, z0, 'w-', linewidth=2)  # Trajectoire du rayon
    ax2.set_title("Ray-following SSF")
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("z [m]")
    fig.colorbar(im2, ax=ax2)
    plt.show()
    ##################################################################################################
    ######                           PHASE                                                         ###
    ##################################################################################################
    print('Plot the phase')
    # Without ray following [left panel]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ph_u= np.angle(u_tot)
    ph_u_follow = np.angle(u_tot_follow)
    im1 = ax1.pcolormesh(X_shifted_tot, Z_plot_tot, ph_u, shading='nearest', cmap='jet')
    ax1.set_title("Usual SSF")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("z [m]")
    fig.colorbar(im1, ax=ax1)

    # With ray following [right panel]
    im2 = ax2.pcolormesh(X_shifted_follow, Z_plot_follow, ph_u_follow, shading='nearest', cmap='jet')
    ax2.plot(x0, z0, 'w-', linewidth=2)  # plot the ray trajectory
    ax2.set_title("Ray-following SSF")
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("z [m]")
    fig.colorbar(im2, ax=ax2)

    plt.show()