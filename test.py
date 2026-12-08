import sys
import torch
import geo_h2o

# ---- molecular geometry ----
geo_option = 1
atom, molecular = geo_h2o.geo_water(geo_option) # input 'nwater'

# ---- test-system parameters (modify these for different systems) ----
basis = 'cc-pvdz'
ntheta = 10000
dtype2 = torch.float32

# ---- common input parameters ----
inp_kwargs = dict(
    atom = atom,
    basis = basis,
    flag_gradient = True,        # calculate gradient or energy only
    aux_basis = 'cc-pvdz-ri',
    maxiter = 50,
    e_convergence = 1.0e-5,
    r_convergence = 1.0e-5,
    flag_diis = True,
    dtype2 = dtype2,
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    ntheta = ntheta,
    seed_index = 0,
)

inp_kwargs.update()
exec(open("THC-sRI-CCSD.py").read(), globals())
