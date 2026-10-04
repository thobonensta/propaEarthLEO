from scipy.integrate import solve_ivp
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

def rayODEsystem(s, y,X,Z,n_grid):
    Re = 6375e3
    x, z, th = y
    n, dndx, dndz = bilinear_n_and_grad(x, z, X, Z, n_grid)
    dx_ds = np.sin(th)
    dz_ds = np.cos(th)
    dtheta_ds = (1 / n) * (dndx * np.cos(th) - dndz * np.sin(th) + n/Re)
    return [dx_ds, dz_ds, dtheta_ds]

def bilinear_n_and_grad(x, z, X, Z, n_grid):
    '''
    function that computes a bilinear interpolation of n. Then it uses this interpolation to
    precomputes the derivatives along x and z needed to calculate the ray trajectory.
    Indeed, the ray can pass inside a cell.
    '''
    Nx, Nz = len(X), len(Z)
    # clamp x and z for the domain limits
    x = np.clip(x, X[0], X[-1])
    z = np.clip(z, Z[0], Z[-1])
    # find lower indices if x not in the grid
    ix = np.searchsorted(X, x) - 1
    iz = np.searchsorted(Z, z) - 1
    # Clip to handle the case when the ray it close to edges
    ix = np.clip(ix, 0, Nx - 2)
    iz = np.clip(iz, 0, Nz - 2)
    dx = X[ix + 1] - X[ix]
    dz = Z[iz + 1] - Z[iz]
    tx = (x - X[ix]) / dx
    tz = (z - Z[iz]) / dz
    # values at cell corners
    n00 = n_grid[ix, iz]
    n10 = n_grid[ix + 1, iz]
    n01 = n_grid[ix, iz + 1]
    n11 = n_grid[ix + 1, iz + 1]
    # interpolate n
    n = (1 - tx) * (1 - tz) * n00 + tx * (1 - tz) * n10 + (1 - tx) * tz * n01 + tx * tz * n11
    # derivatives of the interpolation
    dn_dx = ((1 - tz) * (n10 - n00) + tz * (n11 - n01)) / dx
    dn_dz = ((1 - tx) * (n01 - n00) + tx * (n11 - n10)) / dz
    return n, dn_dx, dn_dz

def solve_ivp_ray_s(Z, X, n_grid, x0=0.0, z0=0.0, theta0_deg=0.0, ds_max=0.1):
    ''' function that computes the trajectory by directly solving the system of the eikonal
    using RK45 with adaptive step that are limited to a certain value.
    Thus we solve
    dx/ds =sin(theta)
    dz/ds =cos(theta)
    dtheta/ds = 1/n(dn/dxcos(theta)-dn/dzsin(theta))
    '''
    theta0 = np.deg2rad(theta0_deg)
    s_span = (0, Z[-1]/np.cos(theta0)) # maximum arc length guess
    sol = solve_ivp(rayODEsystem, s_span, [x0, z0, theta0],t_eval=Z, args=(X,Z,n_grid),max_step=ds_max, rtol=1e-10, atol=1e-12)
    # compute curvature
    curvature = np.zeros_like(sol.t)
    for i, (x, z, th) in enumerate(zip(sol.y[0], sol.y[1], sol.y[2])):
        n, dndx, dndz = bilinear_n_and_grad(x, z, X, Z, n_grid)
        curvature[i] = (1 / n) * (dndx * np.cos(th) - dndz * np.sin(th))
    return sol.y[1], sol.y[0], sol.y[2], curvature  # z(s), x(s), theta(s), curvature

def rayODEsystem_z(z, y, X, Z, n_grid):
    x, th = y
    n, dndx, dndz = bilinear_n_and_grad(x, z, X, Z, n_grid)
    dx_dz = np.tan(th)
    dtheta_dz = (1 / n) * (dndx - dndz * np.tan(th))
    return np.array([dx_dz, dtheta_dz])

def solve_ivp_ray_z(Z, X, n_grid, x0=0.0, theta0_deg=0.0, ds_max=0.1):
    theta0 = np.deg2rad(theta0_deg)
    z_span = (Z[0], Z[-1])
    sol = solve_ivp(rayODEsystem_z, z_span, np.array([x0, theta0]),
                     t_eval=Z, args=(X, Z, n_grid),
                     max_step=ds_max, rtol=1e-10, atol=1e-12)
    x_of_z, th_of_z = sol.y[0], sol.y[1]
    curvature = np.zeros_like(Z)
    for i, (x, th) in enumerate(zip(x_of_z, th_of_z)):
        n, dndx, dndz = bilinear_n_and_grad(x, Z[i], X, Z, n_grid)
        curvature[i] = (1 / n) * (dndx - dndz * np.tan(th))
    return Z, x_of_z, th_of_z, curvature

if __name__ == '__main__':
    c = 3e8
    # Simulation parameters
    f = 300e6  # Simulation frequency [Hz]
    wavelength = c / f
    k0 = 2 * np.pi / wavelength
    zmax = 2 * 1e3  # Maximal range for the simulation - to the end of atm here [m]
    xmax = 512  # Maximal range around the centered ray for the simulation [m]
    # Source parameters
    zs = - 50  # position of the source in x [m]
    xs = xmax / 2  # position of the source in z from the ground [m]
    w0 = 10 * wavelength  # width of the CSP
    # Discretization
    dz = 10 * wavelength
    dx = wavelength / 2
    Nx = int(xmax / dx)
    Nz = int(zmax / dz)
    Napo = int(Nx)
    X = np.linspace(0, xmax, Nx)
    Z = np.linspace(0, zmax, Nz)
    xs, thetas = xs, 10
    zs = 0
    # Free space -> shall be a straight line with no curvature
    n_grid_0 = np.ones((Nx, Nz))
    z0, x0, th0, c0 = solve_ivp_ray_s(Z, X, n_grid_0, xs, zs, thetas, ds_max=dz)
    z0_b, x0_b, th0_b, c0_b = solve_ivp_ray_z(Z, X, n_grid_0, xs, thetas, dz)

    plt.figure(figsize=(12, 7))
    plt.plot(z0,x0)
    plt.plot(z0_b,x0_b)

    plt.show()

    print('Initial elevation',90 - np.rad2deg(np.arctan2(z0[1]-z0[0],x0[1]-x0[0])))
    print('Initial elevation',90 - np.rad2deg(np.arctan2(z0_b[1]-z0_b[0],x0_b[1]-x0_b[0])))

    # Two-layer -> shall see the refraction when intercepting the layer
    xs, thetas = xs, 10
    zs = 0
    n_grid_A = np.ones((Nx, Nz))
    n_grid_A[:, Z >= zmax // 2] = 2
    z0, x0, th0, c0 = solve_ivp_ray_s(Z, X, n_grid_A, xs, zs, thetas, ds_max=dz)
    z0_b, x0_b, th0_b, c0_b = solve_ivp_ray_z(Z, X, n_grid_A, xs, thetas, dz)
    plt.figure(figsize=(12, 7))
    plt.plot(x0, z0)
    plt.plot(x0_b, z0_b)

    plt.show()

    print(np.rad2deg(np.arctan2(x0[10] - x0[0], z0[10] - z0[0])))
    print(np.rad2deg(np.arctan2(x0[-1] - x0[-20], z0[-1] - z0[-20])))