"""External baselines for WO-03g. Fit functions receive sampled links only."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import expit


@dataclass(frozen=True)
class Survey:
    rx: np.ndarray
    ap: np.ndarray
    rssi: np.ndarray  # receiver, AP, band
    visited: np.ndarray
    step: float
    dz: float
    exponent: float

    def path_loss(self, points):
        return 5*self.exponent*np.log10(cdist(points,self.ap)**2+self.dz**2)[...,None]

    def grid(self):
        return (np.indices(self.visited.shape)[::-1].reshape(2,-1).T+.5)*self.step


def ellipse_weights(rx, ap, grid, width):
    """Wilson & Patwari Eq. 9. Co-located horizontal endpoints have no planar ray."""
    if width<=0:
        raise ValueError("ellipse width")
    d = cdist(rx,ap)
    diff = cdist(rx,grid)[:,None,:]+cdist(ap,grid)[None,:,:]
    hit = (diff < d[...,None]+width) & (d[...,None]>0)
    w = sparse.csr_matrix(hit.reshape(-1,len(grid)),dtype=float)
    w.data *= np.repeat(1/np.sqrt(np.where(d>0,d,1)).ravel(),np.diff(w.indptr))
    return w


def covariance(grid, delta):
    if delta<=0:
        raise ValueError("correlation length")
    return np.exp(-cdist(grid,grid)/delta)


def solve_rti(w, y, c, alpha, visited):
    """C W' (W C W' + alpha I)^-1 y. No inverse of C is formed."""
    if alpha<=0:
        raise ValueError("regularization must be positive")
    wc = w@c
    kernel = w@wc.T
    kernel.flat[::len(kernel)+1] += alpha
    x = wc.T@cho_solve(cho_factor(kernel,lower=True),y)
    x[visited.ravel()] = 0
    return np.maximum(x,0)


def h1_penalty(shape):
    h,w = shape
    def diff(n):
        return sparse.diags([-1,1],[0,1],shape=(n-1,n))
    dx = sparse.kron(sparse.eye(h),diff(w))
    dy = sparse.kron(diff(h),sparse.eye(w))
    return (dx.T@dx+dy.T@dy).toarray()


def solve_h1(w,y,penalty,alpha,visited):
    a = (w.T@w).toarray()+alpha*penalty
    x = cho_solve(cho_factor(a,lower=True),w.T@y)
    x[visited.ravel()] = 0
    return np.maximum(x,0)


def ray_indices(start,end,shape):
    """Rasterize a segment between cell centres in row/column order, endpoints included."""
    n = int(np.max(np.abs(np.subtract(end,start))))
    cells = np.rint(np.linspace(start,end,n+1)).astype(int)
    return np.ravel_multi_index(cells.T,shape)


def rays(survey,points):
    starts = np.floor(survey.ap[:,::-1]/survey.step).astype(int)
    ends = np.floor(points[:,::-1]/survey.step).astype(int)
    return [ray_indices(a,b,survey.visited.shape) for b in ends for a in starts]


def line_integrals(survey,x):
    """Geometric length integral for converting native ellipse coefficients to dB/m."""
    lengths = cdist(survey.rx,survey.ap).ravel()
    return np.array([x[r].mean(axis=0)*d for r,d in zip(rays(survey,survey.rx),lengths)])


def fit_rti(s,cfg,seed,h1=False):
    grid = s.grid()
    adjusted = s.rssi+s.path_loss(s.rx)
    n,na,nb = adjusted.shape
    # Split by unique receiver, keeping all repeats, APs and both frequencies together.
    _,group = np.unique(s.rx,axis=0,return_inverse=True)
    assignments = np.random.default_rng(seed).permutation(group.max()+1)%cfg["folds"]
    folds = assignments[group]
    params = []
    scores = []
    spatial = [(None,h1_penalty(s.visited.shape))] if h1 else [
        (delta,covariance(grid,delta)) for delta in cfg["delta_m"]]
    solver = solve_h1 if h1 else solve_rti
    for width in cfg["lambda_m"]:
        w = ellipse_weights(s.rx,s.ap,grid,width)
        for delta,c in spatial:
            for alpha in cfg["alpha"]:
                params.append((width,delta,alpha))
                errors = []
                for f in range(cfg["folds"]):
                    train = folds!=f
                    rows = np.repeat(train,na)
                    p = np.quantile(adjusted[train],cfg["reference_quantile"],axis=0)
                    y = (p-adjusted).reshape(-1,nb)
                    x = solver(w[rows],y[rows],c,alpha,s.visited)
                    errors.append((w[~rows]@x-y[~rows])**2)
                scores.append(np.sqrt(np.concatenate(errors).mean(axis=0)))
    # Single frequency chooses on 2.4 GHz alone. Dual optimizes both bands together.
    values = np.array(scores)
    results = []
    for bands in range(1,nb+1):
        cv = np.sqrt((values[:,:bands]**2).mean(axis=1))
        best = cv.argmin()
        width,delta,alpha = params[best]
        w = ellipse_weights(s.rx,s.ap,grid,width)
        p = np.quantile(adjusted[:,:,:bands],cfg["reference_quantile"],axis=0)
        y = (p-adjusted[:,:,:bands]).reshape(-1,bands)
        x = solver(w,y,dict(spatial)[delta],alpha,s.visited)
        # Native RTI voxel coefficients are not per-metre densities. Match the
        # native link losses with a single positive unit conversion per band.
        line = line_integrals(s,x)
        scale = (line*(w@x)).sum(0)/np.maximum((line*line).sum(0),1e-12)
        density = (x*scale).mean(1).reshape(s.visited.shape)
        results.append(dict(score=density,threshold=4.,native=x,reference=p,width=width,
                            diagnostics=dict(lambda_m=width,delta_m=delta,alpha=alpha,
                                             cv_rmse_db=float(cv[best]),scale=scale,
                                             candidates=params,cv_grid_db=cv)))
    return results


def predict_rti(s,result,points):
    w = ellipse_weights(points,s.ap,s.grid(),result["width"])
    return result["reference"]-s.path_loss(points)-(w@result["native"]).reshape(len(points),len(s.ap),-1)


def clusters(values,count=3):
    """Deterministic 1D Lloyd updates with multiple starts, ordered by increasing loss."""
    a = np.asarray(values).ravel()
    best = np.inf
    for q in (.05,.15,.25):
        centers = np.quantile(a,np.linspace(q,1-q,count))
        for _ in range(50):
            labels = np.searchsorted((centers[1:]+centers[:-1])/2,a)
            sums = np.bincount(labels,weights=a,minlength=count)
            sizes = np.bincount(labels,minlength=count)
            updated = np.divide(sums,sizes,out=centers.copy(),where=sizes>0)
            if np.allclose(updated,centers,atol=1e-9):
                break
            centers = updated
        cost = ((a-centers[labels])**2).sum()
        if cost<best:
            chosen,best = centers.copy(),cost
    return chosen


def classify(s,cfg):
    # Eq. 3–5 on loss rather than power: low loss = k zero.
    raw = cfg.get("raw_rssi",False)
    adjusted = s.rssi if raw else s.rssi+s.path_loss(s.rx)
    k = np.zeros(adjusted.shape[:2],int)
    history = []
    smooth = np.array([adjusted[max(0,i+1-cfg["window"]):i+1].mean(0) for i in range(len(k))])
    for start in range(0,len(k),cfg["update_every"]):
        end = min(len(k), start+cfg["update_every"])
        block = smooth[:end]
        # Per-link frequency association is known. Remove per-AP offsets and pool bands.
        loss = -block.mean(-1) if raw else (np.quantile(block,.85,axis=0)-block).mean(-1)
        c = clusters(loss,cfg["classes"])
        k[start:end] = np.searchsorted((c[1:]+c[:-1])/2,loss[start:end])
        history.append(c.tolist())
    return k,history


def segments(ray,intersections,terminal):
    """Split only at sampled trajectory intersections, never query interior RF."""
    last,prev = 0,0
    for j in range(1,len(ray)):
        if j==len(ray)-1:
            value = terminal
        elif ray[j] in intersections:
            value = intersections[ray[j]]
        else:
            continue
        yield ray[last+1:j],int(value-prev)
        last,prev = j,value


def accumulate(shape,visited,records,mode="fixed",step=1.,fraction=1/6):
    """Alg. 2 fixed signs and Sec. V-C segmented uncertainty-weighted alternative."""
    evidence = np.zeros(visited.size)
    precision = np.zeros(visited.size)
    counts = np.zeros(visited.size,int)
    for ray,k,intersections in records:
        if len(ray)<2:
            continue
        cells = ray[1:-1]
        if k==0:
            evidence[cells] -= step
            precision[cells] += 1
            counts[cells] += 1
            continue
        for cells,delta in segments(ray,intersections,k):
            m = len(cells)
            if not m:
                continue
            if mode=="fixed":
                # Rule 3, with the equal-k free-space increment of Rule 4.
                evidence[cells] += step
                if delta==0:
                    evidence[cells] -= step
                precision[cells] += 1
            elif mode=="segmented":
                if delta==0:
                    evidence[cells] -= step
                    precision[cells] += 1
                else:
                    modes = abs(delta)
                    t = np.arange(1,m+1)/(m+1)
                    centers = (np.arange(modes)+.5)/modes
                    p = np.exp(-.5*((t[:,None]-centers)/(fraction/modes))**2).max(1)
                    weight = 1/(m+1)**2
                    evidence[cells] += (2*p-1)*weight
                    precision[cells] += weight
            else:
                raise ValueError(mode)
            counts[cells] += 1
    if mode=="segmented":
        evidence /= np.maximum(precision,1e-12)
    score = expit(evidence).reshape(shape)
    score[visited] = 0
    decided = (evidence.reshape(shape)!=0)|visited
    return score,decided,counts.reshape(shape)


def count_runs(s,wall,points):
    def crossings(ray):
        occupied = wall.ravel()[ray]
        return np.count_nonzero(occupied & ~np.r_[False,occupied[:-1]])
    return np.array([crossings(r) for r in rays(s,points)]).reshape(len(points),len(s.ap),1)


def fit_r07(s,cfg,mode="fixed",focus=True):
    k,history = classify(s,cfg)
    order = np.argmax(s.rssi.mean(2),axis=1)
    paths = rays(s,s.rx)
    seen = [{} for _ in s.ap]
    records = []
    for i,selected in enumerate(order):
        for j in range(len(s.ap)):
            ray = paths[i*len(s.ap)+j]
            if not focus or j==selected:
                records.append((ray,k[i,j],seen[j].copy()))
            seen[j][ray[-1]] = k[i,j]
    score,decided,count = accumulate(s.visited.shape,s.visited,records,mode,
                                     cfg["log_odds_step"],cfg["gaussian_width_fraction"])
    # Neutral unknowns count as non-walls only for the full-domain benchmark.
    wall = score>.5
    # Separate, observation-only multi-wall readout. Not an original R07 output.
    x = count_runs(s,wall,s.rx)
    adjusted = s.rssi+s.path_loss(s.rx)
    xc = x-x.mean(0)
    coefficient = np.maximum(0,-(xc*(adjusted-adjusted.mean(0))).sum((0,1))/max(float((xc**2).sum()),1e-12))
    reference = (adjusted+coefficient*x).mean(0)
    return dict(score=score,threshold=np.nextafter(.5,1.),decided=decided,reference=reference,
                coefficient=coefficient,diagnostics=dict(k=k,centroids=history,focus=focus,mode=mode,
                raw_rssi=cfg.get("raw_rssi",False),
                mapped_counts=np.bincount([r[1] for r in records],minlength=3),
                k_counts=np.bincount(k.ravel(),minlength=3),hits=count,loss_per_wall_db=coefficient))


def predict_r07(s,result,points):
    return result["reference"]-s.path_loss(points)-result["coefficient"]*count_runs(s,result["score"]>.5,points)
