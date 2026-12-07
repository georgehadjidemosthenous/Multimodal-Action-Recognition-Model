"""Small synthetic unit checks; no real training/test dataset required."""
import tempfile
from pathlib import Path
import numpy as np
from stage3_mocap_cv import representation, read_clip, half_delta

def main():
    rng = np.random.default_rng(4256)
    clouds = []
    for t,n in enumerate([9,4,11]):
        p = np.column_stack([rng.normal(size=(n,3))*0.2+[t*0.1,0,0.8],
                             np.eye(4)[rng.integers(0,4,n)]]).astype(np.float32)
        clouds.append(p)
    times = np.array([0.,0.8,2.])
    a = representation(clouds,times)
    assert a["enhanced"].shape == (151,) and a["global_features"].shape == (3,7)
    b = representation([p[rng.permutation(len(p))] for p in clouds],times)
    np.testing.assert_allclose(a["enhanced"],b["enhanced"],atol=1e-6)
    shifted = [np.column_stack([p[:,:3]+[4,-1,0],p[:,3:]]) for p in clouds]
    c = representation(shifted,times)
    for p,q in zip(a["points"],c["points"]):
        np.testing.assert_allclose(p,q,atol=1e-5)
    np.testing.assert_allclose(a["enhanced"],c["enhanced"],atol=1e-5)
    one = representation(clouds[:1],times[:1])
    assert np.isfinite(one["enhanced"]).all() and np.all(one["enhanced"][60:150] == 0)
    h = rng.normal(size=(3,5))
    np.testing.assert_allclose(half_delta(h[::-1]),-half_delta(h))
    # Garbage in padded entries must never influence results.
    x = np.full((4,12,7),np.nan,np.float32)
    m = np.zeros((4,12),bool)
    for j,p in enumerate(clouds):
        x[j,:len(p)] = p; m[j,:len(p)] = True
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/"clip.npz"
        np.savez_compressed(path,mocap=x,marker_mask=m,frame_mask=[1,1,1,0],times=[0,.8,2,0])
        r,t = read_clip(path,3)
        np.testing.assert_allclose(representation(r,t)["enhanced"],a["enhanced"],atol=1e-6)
    print("PASS: feature dimensions, masks, permutation/XY translation invariance, one-frame clips and reversal.")
    try:
        import torch
    except ImportError:
        print("SKIP: neural checks (PyTorch not installed).")
        return
    from mocap_neural import MocapNet,collate
    torch.manual_seed(4256)
    x1 = dict(a,label=0)
    x2 = dict(one,label=1)
    x3 = dict(b,label=0)
    reverse = dict(a,points=a["points"][::-1],global_features=a["global_features"][::-1].copy(),label=0)
    for name in ("M2","M3","M4"):
        net = MocapNet(name).eval()
        with torch.no_grad():
            pred = net(*collate([x1])[:-1])
            batched = net(*collate([x2,x1,x3])[:-1])
            torch.testing.assert_close(pred[0],batched[1],atol=1e-5,rtol=1e-5)
            torch.testing.assert_close(batched[1],batched[2],atol=1e-5,rtol=1e-5)
            rev = net(*collate([reverse])[:-1])
            if name == "M2":
                torch.testing.assert_close(pred,rev,atol=1e-5,rtol=1e-5)
        # Verify a backward pass with different-length clips.
        net.train()
        *inp,y = collate([x1,x2])
        loss = torch.nn.functional.cross_entropy(net(*inp),y)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        print(f"PASS: {name} padding, permutation invariance, backward pass; {sum(p.numel() for p in net.parameters())} parameters.")

if __name__ == "__main__":
    main()
