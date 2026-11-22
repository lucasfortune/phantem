"""Structure criteria with controls and ceilings: a patch discriminator (real versus synthetic) and
detector responses, for the planted-defect arms of a volume.
    python discriminator.py <volume> [--ceiling-only] [--seeds N] [--interior CLASS] [--patch PX]
--ceiling-only: only the ceilings and the real's detector response, no arms.
--interior CLASS: patches centred inside that class's interior (eroded 2 px), so the discrete
elements of other classes do not dominate; --patch 16 shrinks the receptive field to the texture scale.
(a) Discriminator: a small CNN on 32 px patches, real (the window) versus synthetic (clean arm
    plus the pair's own noise realisation, so every arm carries the same noise). Train on the lower
    half of z, test on the upper half (no spatial leakage); AUC on the test half; 3 seeds.
    Both sets are scaled by the real window's mean and sd (same affine), so contrast differences
    stay visible. A spectrum-only reference discriminator (logistic regression on the log radial
    PSD of the patch) says what the CNN sees beyond second-order statistics.
    Ceiling: real left half versus real right half of the window (regional variation of real
    structure, same z protocol).
(b) Detector response: LoG maxima counts above k sd (k = 3..6, sd from the LoG response of the
    noise crop) and the ridge-filter response percentiles, real versus every arm. Agreement is the
    ratio arm/real of the counts.
Arms: cur (data/renders/stacks/<vol>/pair_s0_clean.tif) and the planted_defects stacks in
data/measurements/stacks/<vol>/ (notex, noelem, flat, wrongmem, cur+rem, flat+rem), each plus
the pair's noise; plus cur with empirical noise (data/renders/stacks/<vol>/emp_s0_noisy.tif) where it exists.
Writes data/measurements/discriminator_<vol>[_int<CLASS>_p<PX> | _p<PX>][_ceiling].json
"""
import json, sys, time
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage
from skimage.filters import sato
import torch, torch.nn as nn
HERE = Path(__file__).resolve().parent
import paths as PATHS                                                     # noqa: E402
import volumes as VR, render_layers as RL                  # noqa: E402
from window_metrics import window                                            # noqa: E402
import class_spectra as CS                                           # noqa: E402
OUT = PATHS.MEASURED; STK = OUT / "stacks"; PS = 32
DEV = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

def patches(vol, zs, rng, n, mask=None):
    """n random 32 px patches from slices zs (optionally with the patch centre inside mask)."""
    out = []; Z, Y, X = vol.shape; tries = 0
    while len(out) < n:
        z = rng.choice(zs); y = rng.integers(0, Y - PS); x = rng.integers(0, X - PS); tries += 1
        if mask is not None and not mask[z, y + PS // 2, x + PS // 2]:
            if tries > 200 * n and len(out) < n // 50:            # guard: stop when the mask barely covers these slices
                raise SystemExit(f"patch sampler: mask covers too little of slices {zs[0]}..{zs[-1]} ({len(out)} patches after {tries} tries)")
            continue
        out.append(vol[z, y:y + PS, x:x + PS])
    return np.stack(out).astype(np.float32)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(c(1, 16), c(16, 32), c(32, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))
    def forward(self, x):
        return self.f(x).squeeze(1)

def auc(score, y):
    r = np.argsort(np.argsort(score)) + 1; n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def train_test(a_tr, b_tr, a_te, b_te, seed, epochs=6):
    torch.manual_seed(seed)
    xtr = torch.tensor(np.concatenate([a_tr, b_tr])[:, None]); ytr = torch.tensor(np.r_[np.zeros(len(a_tr)), np.ones(len(b_tr))], dtype=torch.float32)
    xte = torch.tensor(np.concatenate([a_te, b_te])[:, None]); yte = np.r_[np.zeros(len(a_te)), np.ones(len(b_te))]
    net = Net().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3); lossf = nn.BCEWithLogitsLoss()
    n = len(xtr); g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]; xb, yb = xtr[idx].to(DEV), ytr[idx].to(DEV)
            opt.zero_grad(); loss = lossf(net(xb), yb); loss.backward(); opt.step()
    net.eval(); sc = []
    with torch.no_grad():
        for i in range(0, len(xte), 1024):
            sc.append(net(xte[i:i + 1024].to(DEV)).cpu().numpy())
    return auc(np.concatenate(sc), yte)

def spec_features(x):
    w = np.outer(np.hanning(PS), np.hanning(PS)); k = CS.AS._kgrid(PS); kb = np.linspace(0, 0.5, 13); idx = np.digitize(k.ravel(), kb) - 1
    f = []
    for p in x:
        s = np.abs(np.fft.fft2((p - p.mean()) * w)) ** 2
        r = np.bincount(idx, s.ravel(), len(kb))[:12] / np.maximum(np.bincount(idx, minlength=len(kb))[:12], 1)
        f.append(np.r_[np.log(r + 1e-9), p.mean(), p.std()])
    return np.array(f, np.float32)

def logreg_auc(a_tr, b_tr, a_te, b_te, seed):
    ftr = spec_features(np.concatenate([a_tr, b_tr])); fte = spec_features(np.concatenate([a_te, b_te]))
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-9; ftr = (ftr - mu) / sd; fte = (fte - mu) / sd
    ytr = np.r_[np.zeros(len(a_tr)), np.ones(len(b_tr))]; yte = np.r_[np.zeros(len(a_te)), np.ones(len(b_te))]
    rng = np.random.default_rng(seed); w = rng.normal(0, 0.01, ftr.shape[1]); b = 0.0
    for _ in range(400):
        p = 1 / (1 + np.exp(-(ftr @ w + b))); g = p - ytr; w -= 0.1 * (ftr.T @ g / len(g) + 1e-3 * w); b -= 0.1 * g.mean()
    return auc(fte @ w + b, yte)

def compare(A, B, seeds, n=12000, mask=None):
    """AUC of B-vs-A with the z protocol: train z < Z/2, test z >= Z/2."""
    Z = A.shape[0]; ztr, zte = np.arange(0, Z // 2), np.arange(Z // 2, Z); res = dict(cnn=[], spectral=[])
    for s in range(seeds):
        rng = np.random.default_rng(s)
        a_tr, b_tr = patches(A, ztr, rng, n, mask), patches(B, ztr, rng, n, mask); a_te, b_te = patches(A, zte, rng, n // 3, mask), patches(B, zte, rng, n // 3, mask)
        res["cnn"].append(train_test(a_tr, b_tr, a_te, b_te, s)); res["spectral"].append(logreg_auc(a_tr, b_tr, a_te, b_te, s))
    return {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), seeds=v) for k, v in res.items()}

def detector_response(vol, crop, sigmas):
    out = {}
    for sg in sigmas:
        L = ndimage.gaussian_laplace(vol, sg) * sg ** 2; sd = (ndimage.gaussian_laplace(crop, sg) * sg ** 2).std()
        mx = L == ndimage.maximum_filter(L, size=5)
        out[f"log_sigma{sg}"] = {f"k{k}": int((mx & (L >= k * sd)).sum()) for k in (3, 4, 5, 6)}
    z = vol.shape[0] // 2; rid = sato(-vol[z], sigmas=[1.5, 2.5], black_ridges=False)
    out["ridge_slice_percentiles"] = {str(q): float(np.percentile(rid, q)) for q in (90, 99, 99.9)}
    return out

def run(vol, ceiling_only=False, seeds=3, interior=None, patch=32):
    global PS; PS = patch
    s = VR.spec(vol); ws = VR.window_spec(s)
    labels = window(RL._read_volume(str(s["labels"])), ws)
    imask = np.stack([ndimage.binary_erosion(sl, iterations=2) for sl in labels == int(interior)]) if interior is not None else None
    tag = f"_int{interior}_p{patch}" if interior is not None else (f"_p{patch}" if patch != 32 else "")
    real = window(RL._read_volume(str(s["tomogram"])).astype(np.float32), ws); mu, sd = real.mean(), real.std()
    norm = lambda v: (v - mu) / sd
    res = dict(volume=vol, display_name=VR.NAME[vol], device=str(DEV), seeds=seeds, ceilings={}, arms={}, detector={})
    t = time.time()
    X = real.shape[2]; left = np.zeros(real.shape, bool); left[:, :, :X // 2] = True; right = ~left
    if imask is not None:
        left &= imask; right &= imask
    rn = norm(real); res["ceilings"]["real_left_vs_right"] = dict(cnn=[], spectral=[])
    # left vs right: patches from the left half as class 0, from the right half as class 1
    Z = real.shape[0]; ztr, zte = np.arange(0, Z // 2), np.arange(Z // 2, Z)
    for sd_ in range(seeds):
        rng = np.random.default_rng(sd_)
        a_tr, b_tr = patches(rn, ztr, rng, 12000, left), patches(rn, ztr, rng, 12000, right); a_te, b_te = patches(rn, zte, rng, 4000, left), patches(rn, zte, rng, 4000, right)
        res["ceilings"]["real_left_vs_right"]["cnn"].append(train_test(a_tr, b_tr, a_te, b_te, sd_)); res["ceilings"]["real_left_vs_right"]["spectral"].append(logreg_auc(a_tr, b_tr, a_te, b_te, sd_))
    res["ceilings"]["real_left_vs_right"] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), seeds=v) for k, v in res["ceilings"]["real_left_vs_right"].items()}
    print("ceiling left/right", res["ceilings"]["real_left_vs_right"], f"{time.time() - t:.0f}s", flush=True)
    crop = CS.load_crop(s).astype(np.float32)
    res["detector"]["real"] = detector_response(real, crop, (2, 4) if s["modality"] == "cryoet" else (1.5, 2.5))
    if not ceiling_only:
        cur = tifffile.imread(PATHS.RENDERS / "stacks" / vol / "pair_s0_clean.tif").astype(np.float32)
        noise = tifffile.imread(PATHS.RENDERS / "stacks" / vol / "pair_s0_noisy.tif").astype(np.float32) - cur
        arms = {"cur": cur + noise}
        arms.update({a: tifffile.imread(STK / vol / f"{a}_clean.tif").astype(np.float32) + noise for a in ("notex", "noelem", "flat", "wrongmem", "cur+rem", "flat+rem") if (STK / vol / f"{a}_clean.tif").exists()})
        emp = PATHS.RENDERS / "stacks" / vol / "emp_s0_noisy.tif"
        if emp.exists():
            arms["cur (empirical noise)"] = tifffile.imread(emp).astype(np.float32)
        for a, v in arms.items():
            vw = window(v, ws); res["arms"][a] = compare(rn, norm(vw), seeds, mask=imask); res["detector"][a] = detector_response(vw, crop, (2, 4) if s["modality"] == "cryoet" else (1.5, 2.5))
            print(f"arm {a:24s} cnn {res['arms'][a]['cnn']['mean']:.3f}+-{res['arms'][a]['cnn']['sd']:.3f} spectral {res['arms'][a]['spectral']['mean']:.3f} | LoG counts", {k: v_ for k, v_ in res["detector"][a].items() if k.startswith("log")}, f"{time.time() - t:.0f}s", flush=True)
    print("real LoG counts", {k: v for k, v in res["detector"]["real"].items() if k.startswith("log")})
    res.update(interior_class=interior, patch_px=patch)
    json.dump(res, open(OUT / f"discriminator_{vol}{tag}{'_ceiling' if ceiling_only else ''}.json", "w"), indent=1)

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; seeds = 3
    if "--seeds" in sys.argv:
        seeds = int(sys.argv[sys.argv.index("--seeds") + 1])
    interior = sys.argv[sys.argv.index("--interior") + 1] if "--interior" in sys.argv else None
    patch = int(sys.argv[sys.argv.index("--patch") + 1]) if "--patch" in sys.argv else 32
    run(args[0], ceiling_only="--ceiling-only" in sys.argv, seeds=seeds, interior=interior, patch=patch)
