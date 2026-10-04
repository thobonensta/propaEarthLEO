from utilsSource.ComplexSourcePoint import CSP
from utilsSpace.phaseScreen import phasescreenwide
from utilsSpace.apodisation import HanningWindowUpDown, PMLEdgesUpDown
from utilsSSF.SSF import waDSSF
from utilsSSF.propaFreeSpace import propa_FS_widediscrete
from utilslSSW.lSSW import lSSW
import numpy as np
import time
import matplotlib

for backend in ['Qt5Agg', 'TkAgg', 'MacOSX', 'Agg']:
    try:
        matplotlib.use(backend, force=True)
        import matplotlib.pyplot as plt

        print(f"Using backend: {matplotlib.get_backend()}")
        break
    except Exception as e:
        print(f"Failed to use backend {backend}: {e}")
import matplotlib.pyplot as plt

if __name__ == '__main__':
    c = 3e8
    # Simulation parameters
    f = 6e9 # Simulation frequency [Hz]
    wavelength = c/f
    k0 = 2*np.pi/wavelength
    xmax = 100*1e3 # Maximal range for the simulation - to the end of atm here [m]
    zmax = 256 # Maximal range around the centered ray for the simulation [m]
    # Source parameters
    xs = - 50 # position of the source in x [m]
    zs = zmax/2 # position of the source in z from the ground [m]
    w0 = 20*wavelength # width of the CSP
    # Discretization
    dx = 100*wavelength
    dz = wavelength/2
    Nx = int(xmax/dx)
    Nz = int(zmax/dz)
    Napo = int(Nz)
    # Source field (CSP placed at [xs,zs] with a width w0)
    x0 = 0
    u,_ = CSP(xs,zs,w0,x0,k0,dz,Nz+Napo)
    u0 = np.zeros(Napo+Nz+Napo,dtype='complex')
    u0[Napo:] = u
    # Polarisation
    polar = 'TE'
    # Ground parameters
    condG = 'None' # condition of the ground [PEC or Dielectric or None]
    epsr1 = 1.0
    epsr2 = 1.0
    # Refractive index
    n = np.ones(Napo+Nz+Napo)
    noise = np.random.normal(0, 0.001, Napo+Nz+Napo)
    n = n #+ noise

    # @TODO add other refractive index
    ############################################################################################

    # Defining the space operator
    L = phasescreenwide(dx,n,k0)
    # Defining the apodisation layer
    #A = HanningWindowUpDown(zmax,dz,Nz,Napo)
    A = PMLEdgesUpDown(dz,Nz,Napo,slope=0.8)
    ############################################################################################

    # Propagation with SSF
    t0 = time.perf_counter()
    P = propa_FS_widediscrete(k0,dx,dz,Napo+Nz+Napo)

    ussf = waDSSF(u0,x0,zs,k0,epsr1,epsr2,dx,Nx,Nz,0,Napo,P,L,A,polar,condG)
    print('Time SSF : ',time.perf_counter()-t0)

    # Propagation with SSW
    # family = 'sym6'
    # level = 1
    # Vs = 1e-3*np.max(np.abs(u0))
    # Vp = 1e-4
    # t0 = time.perf_counter()
    # ussw = lSSW(u0,x0,zs,k0,epsr1,epsr2,dx,Nx,dz,Nz,0,Napo,L,A,polar,condG,family,level,Vs,Vp)
    # print('Time SSW : ',time.perf_counter()-t0)

    plt.figure()
    ussfdB = 20*np.log10(np.abs(ussf.T)+1e-15)
    vmax = np.max(ussfdB)
    vmin = vmax - 50
    extent = [x0,xmax,-zmax/2,zmax/2]
    plt.imshow(ussfdB,extent=extent,aspect='auto',origin='lower',vmax=vmax,vmin=vmin,cmap='gnuplot',interpolation='none')
    plt.colorbar()
    plt.xlabel('Range in propagation direct [m]')
    plt.ylabel('Range in transverse direction [m]')
    # plt.figure()
    # usswdB = 20*np.log10(np.abs(ussw.T)+1e-15)
    # vmax = np.max(usswdB)
    # vmin = vmax - 50
    # extent = [x0,xmax,-zmax/2,zmax/2]
    # plt.imshow(usswdB,extent=extent,aspect='auto',origin='lower',vmax=vmax,vmin=vmin,cmap='gnuplot',interpolation='none')
    # plt.colorbar()
    # plt.xlabel('Range in propagation direct [m]')
    # plt.ylabel('Range in transverse direction [m]')
    plt.show()




