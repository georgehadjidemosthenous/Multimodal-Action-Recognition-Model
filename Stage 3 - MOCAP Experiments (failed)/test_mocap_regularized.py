"""Synthetic tests. Real-data metrics are produced only by the CV runner."""
import numpy as np
from stage3_mocap_cv import representation
from mocap_regularized import (VARIANTS,AUGMENTATION,augment_clip,fit_point_scaler,
                              scale_points,reconstruct_clouds,build_model)
from stage3_m3_retrain import fit_scalers,transform_clip,restore_point_scaler
from tempfile import TemporaryDirectory
from pathlib import Path

def main():
    rng=np.random.default_rng(9)
    clips=[]
    for lengths in ([1],[3,7,12],[8,6],[6,12,11,5]):
        clouds=[]
        for n in lengths:
            p=np.column_stack([rng.normal(size=(n,3))*0.2 + [0,0,0.8],
                               np.eye(4)[rng.integers(0,4,n)]]).astype(np.float32)
            clouds.append(p)
        clips.append(representation(clouds,np.arange(len(clouds))))
    gs,ds=fit_scalers(clips,[0,1,2])
    ps=fit_point_scaler(clips,[0,1,2])
    assert ps.mean_.shape==(3,)
    expected=np.mean([np.mean([p[:,:3].mean(0) for p in c["points"]],axis=0) for c in clips[:3]],axis=0)
    np.testing.assert_allclose(ps.mean_,expected,atol=1e-6)
    for original in clips:
        raw=reconstruct_clouds(original)
        rebuilt=representation(raw,np.arange(len(raw)))
        for p,q in zip(original["points"],rebuilt["points"]):
            np.testing.assert_allclose(p,q,atol=2e-6)
        identity=dict(rotation_degrees=0.,scale_min=1.,scale_max=1.,noise_std=0.,marker_drop=0.)
        a=augment_clip(original,np.random.default_rng(1),identity)
        np.testing.assert_allclose(a["global_features"],original["global_features"],atol=2e-6)
        for p,q in zip(a["points"],original["points"]):
            np.testing.assert_allclose(p,q,atol=2e-6)
        a=augment_clip(original,np.random.default_rng(2))
        b=augment_clip(original,np.random.default_rng(2))
        assert len(a["points"])==len(original["points"])
        for x,y,z in zip(a["points"],b["points"],original["points"]):
            np.testing.assert_array_equal(x,y)
            assert min(3,len(z))<=len(x)<=len(z) and np.isfinite(x).all()
            assert np.isin(x[:,3:], [0,1]).all()
        assert np.isfinite(a["global_features"]).all()
        scaled=scale_points(a["points"],ps)
        for p,q in zip(a["points"],scaled):
            np.testing.assert_array_equal(p[:,3:],q[:,3:])
    with TemporaryDirectory() as d:
        p=Path(d)/"scalers.npz"
        np.savez_compressed(p,point_mean=ps.mean_,point_scale=ps.scale_,point_var=ps.var_)
        restored=restore_point_scaler(p)
        np.testing.assert_array_equal(ps.transform(clips[3]["points"][0][:,:3]),restored.transform(clips[3]["points"][0][:,:3]))
    print("PASS: clip/frame-weighted XYZ scaling, source preservation, augmentation identity and reproducibility, nonempty frames, scaler reload.")
    try:
        import torch
        from mocap_neural import collate
    except ImportError:
        print("SKIP: PyTorch unavailable; run the neural checks locally.")
        return
    for v in VARIANTS:
        model=build_model(v)
        assert sum(p.numel() for p in model.parameters())==VARIANTS[v]["params"]
        sc=ps if VARIANTS[v]["point_scaler"] else None
        items=[transform_clip(c,i%8,gs,ds,sc) for i,c in enumerate(clips)]
        *inputs,y=collate(items)
        model.eval()
        with torch.no_grad():
            h=model.encode(*inputs)
            logits=model(*inputs)
            assert h.shape==(4,32) and logits.shape==(4,8)
            one=model(*collate([items[0]])[:-1])
            torch.testing.assert_close(one[0],logits[0],atol=1e-5,rtol=1e-5)
        model.train()
        loss=torch.nn.functional.cross_entropy(model(*inputs),y,label_smoothing=VARIANTS[v]["smoothing"])
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        print(f"PASS: {v}: parameter count, padding invariance, 32-d embedding, backward pass")

if __name__=="__main__":
    main()
