"""Regularized M3 variants. Geometry and scalers are independent of PyTorch."""
import numpy as np
from sklearn.preprocessing import StandardScaler

VARIANTS = {
    "M3":    dict(slim=False, point_scaler=False, augment=False, weight_decay=0.001, smoothing=0.0, params=10248),
    "M3-R1": dict(slim=True,  point_scaler=False, augment=False, weight_decay=0.001, smoothing=0.0, params=3816),
    "M3-R2": dict(slim=True,  point_scaler=True,  augment=False, weight_decay=0.001, smoothing=0.0, params=3816),
    "M3-R3": dict(slim=True,  point_scaler=True,  augment=True,  weight_decay=0.001, smoothing=0.0, params=3816),
    "M3-R4": dict(slim=True,  point_scaler=True,  augment=True,  weight_decay=0.02,  smoothing=0.05, params=3816),
}
AUGMENTATION = dict(rotation_degrees=30.0, scale_min=0.94, scale_max=1.06,
                    noise_std=0.02, marker_drop=0.15)


def build_model(variant):
    from torch import nn
    from mocap_neural import MocapNet

    if not VARIANTS[variant]["slim"]:
        return MocapNet("M3")
    # The inherited encode/forward implement exactly the original masked M3
    # mean/max/half-difference and duration architecture; only widths change.
    class SlimM3(MocapNet):
        def __init__(self):
            nn.Module.__init__(self)
            self.variant = "M3"
            self.point = nn.Sequential(nn.Linear(7,16), nn.LayerNorm(16),
                nn.ReLU(), nn.Dropout(0.20), nn.Linear(16,32), nn.ReLU())
            self.frame = nn.Sequential(nn.Linear(71,16), nn.LayerNorm(16),
                nn.ReLU(), nn.Dropout(0.25))
            self.embedding = nn.Sequential(nn.Linear(49,32), nn.LayerNorm(32),
                nn.ReLU(), nn.Dropout(0.35))
            self.classifier = nn.Linear(32,8)
    return SlimM3()


def fit_point_scaler(clips, indices):
    """Fit XYZ only; equal weighting for clips and for frames within each clip."""
    rows, weights = [], []
    for i in indices:
        points = clips[i]["points"]
        T = len(points)
        for p in points:
            rows.append(p[:, :3])
            weights.append(np.full(len(p), 1.0/(T*len(p)), dtype=np.float64))
    return StandardScaler().fit(np.concatenate(rows), sample_weight=np.concatenate(weights))


def scale_points(points, scaler=None):
    if scaler is None:
        return points
    out = []
    for p in points:
        q = p.copy()
        q[:, :3] = scaler.transform(p[:, :3]).astype(np.float32)
        # Source indicators unchanged.
        out.append(q)
    return out


def reconstruct_clouds(clip):
    """Undo clip-local pose normalization. XY remains clip-relative, Z absolute."""
    scale = clip["scale"]
    clouds = []
    for p,g in zip(clip["points"],clip["global_features"]):
        q = p.copy()
        q[:, :3] = p[:, :3]*scale + g[:3]
        clouds.append(q)
    return clouds


def augment_clip(clip, rng, config=AUGMENTATION):
    """Augment real points only; consistent clip-level rotation and scaling.
    Rebuild local/global features BEFORE fold scalers are applied.
    """
    raw = reconstruct_clouds(clip)
    angle = np.deg2rad(rng.uniform(-config["rotation_degrees"], config["rotation_degrees"]))
    c,s = np.cos(angle), np.sin(angle)
    rot = np.array([[c,-s,0],[s,c,0],[0,0,1]],dtype=np.float32)
    jitter = float(rng.uniform(config["scale_min"],config["scale_max"]))
    # Scale about the clip center, not an unverified ground origin. Rotation
    # about Z preserves gravity. Same transform across every frame.
    origin = np.array([0.,0.,np.median(clip["global_features"][:,2])],dtype=np.float32)
    clouds = []
    for p in raw:
        xyz = ((p[:, :3] - origin) @ rot.T)*jitter + origin
        xyz += rng.normal(0,config["noise_std"]*clip["scale"],size=xyz.shape).astype(np.float32)
        # Drop only real markers; retain at least min(3, original count).
        keep = rng.random(len(p)) >= config["marker_drop"]
        minimum = min(3,len(p))
        if keep.sum() < minimum:
            extra = rng.choice(np.flatnonzero(~keep),size=minimum-int(keep.sum()),replace=False)
            keep[extra] = True
        q = p[keep].copy()
        q[:, :3] = xyz[keep]
        clouds.append(q)
    centers = np.stack([np.median(p[:, :3],axis=0) for p in clouds])
    reference = np.median(centers,axis=0)
    local = [p[:, :3]-center for p,center in zip(clouds,centers)]
    radii = [np.quantile(np.linalg.norm(p,axis=1),0.9) for p in local]
    body_scale = float(np.median(radii))
    if not np.isfinite(body_scale) or body_scale <= 1e-6:
        body_scale = 1.0
    # As in the clean representation, use the augmented radius proxy.
    # Uniform scale jitter is mostly cancelled in local XYZ, intentionally;
    # global displacement, extent and log(scale) retain the physical perturbation.
    points, globals_ = [], []
    for raw, xyz, center in zip(clouds,local,centers):
        p = raw.copy()
        p[:, :3] = xyz/body_scale
        points.append(p)
        extent = np.quantile(raw[:, :3],0.9,axis=0)-np.quantile(raw[:, :3],0.1,axis=0)
        globals_.append(np.asarray([*(center[:2]-reference[:2]),center[2],
                                    *extent,np.log(body_scale)],dtype=np.float32))
    return dict(points=points, global_features=np.stack(globals_),
                duration=clip["duration"], scale=body_scale)
