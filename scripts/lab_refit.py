import numpy as np
import run_wo04b2_real_lab as lab
from prowl_tomo import real_lab_eval as ev
INPUTS = {"given_ap2":None,"blind_prowl_n20":("PROWL",2.),"blind_prowl_n15":("PROWL",1.5),
          "blind_l2_n20":("L2",2.),"blind_l2_n15":("L2",1.5)}
IMAGES = ["Classic_RTI","Pixel_TV"]
PREDICTORS = ["IDW","Distance",*IMAGES]


def locate(xy,y,spec,given=None):
    if spec is None:
        if given is None:
            raise ValueError("Missing AP")
        return np.asarray(given)
    if given is not None:
        raise ValueError("Reference in blind search")
    method,exponent = spec
    return ev.blind_ap(xy,y,exponent,method)["xy_m"]


def fit_maps(x,lengths,ellipse,power,visited,cov):
    """WO-04b3 equations and stopping tolerances, with extra iterations for slow folds."""
    from scipy.optimize import minimize
    beta = np.linalg.lstsq(x,power,rcond=None)[0]
    bounds = [(None,None)]*len(beta)+[(0.,0. if v else None) for v in visited]
    opt = minimize(ev.pixel_objective,np.r_[beta,np.zeros(len(visited))],
                   args=(x,lengths,power),method="L-BFGS-B",jac=True,bounds=bounds,
                   options=dict(maxiter=10000,ftol=1e-10,gtol=1e-6))
    if not opt.success:
        raise RuntimeError(opt.message)
    proj = np.eye(len(x))-x @ np.linalg.pinv(x)
    w = ellipse.copy()
    w[:,visited] = 0
    native = ev.solve_rti(proj@w,-proj@power,cov,ev.ALPHA,visited)
    loss = w@native
    ref = np.linalg.lstsq(x,power+loss,rcond=None)[0]
    line = lengths@native
    scale = (line@loss)/max(line@line,1e-12)
    return dict(distance=beta,pixel=opt.x[:len(beta)],rti=ref,Pixel_TV=opt.x[len(beta):],
                Classic_RTI=native*scale,native=native,rti_scale=scale,iterations=opt.nit)


def build_maps(xy, y, use, given):
    pts = xy[use]
    v = y[use]
    seen = np.zeros(ev.SHAPE, bool)
    seen[tuple((pts[:, ::-1] / ev.STEP).astype(int).T)] = True
    result = {}
    for k, spec in INPUTS.items():
        ap = locate(pts, v, spec, None if spec else given)
        x, d, w, cov = ev.links(pts, [ap])
        fit = fit_maps(x, d, w, v, seen.ravel(), cov)
        result[k] = dict(
            ap=np.asarray(ap),
            covered=(d > 0).any(0) & ~seen.ravel(),
            **{z: fit[z] for z in IMAGES},
        )
    return result


