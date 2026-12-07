"""Synthetic checks for fold scalers and temporal encoders."""
import numpy as np
from tempfile import TemporaryDirectory
from pathlib import Path
from fusion_data import prepare_fold,save_scalers,restore_scalers

def main():
    rng=np.random.default_rng(42)
    exo=[rng.normal(size=(t,512)).astype(np.float32) for t in [1,3,7,2]]
    text=rng.normal(size=(4,384)).astype(np.float32)
    mocap=rng.normal(size=(4,32)).astype(np.float32)
    y=np.arange(4)
    tr,va,es,ts=prepare_fold(exo,text,mocap,y,np.array([0,1,2]),np.array([3]))
    np.testing.assert_allclose(es.mean_,np.mean([a.mean(0) for a in exo[:3]],axis=0),atol=1e-6)
    with TemporaryDirectory() as d:
        f=Path(d)/"scalers.npz";save_scalers(f,es,ts);es2,ts2=restore_scalers(f)
        np.testing.assert_array_equal(es.transform(exo[3]),es2.transform(exo[3]))
        np.testing.assert_array_equal(ts.transform(text[3:]),ts2.transform(text[3:]))
    print("PASS: training-only clip-weighted scaling and scaler reload.")
    try: import torch
    except ImportError:
        print("SKIP: PyTorch unavailable; run neural checks locally.")
        return
    from fusion_model import FusionNet,collate,half_delta,masked_std
    torch.manual_seed(4256)
    batch=collate(tr+va); *inp,labels=batch
    x,mask,m,s=inp
    assert torch.all(half_delta(x,mask)[0]==0) and torch.all(masked_std(x,mask)[0]==0)
    for name,n in [("F1",34440),("F2",35464),("F3",38216)]:
        net=FusionNet(name).eval()
        assert sum(p.numel() for p in net.parameters())==n
        with torch.no_grad():
            out=net(*inp)
            assert out.shape==(4,8)
            for i,d in enumerate(tr+va):
                one=net(*collate([d])[:-1])
                torch.testing.assert_close(one[0],out[i],atol=1e-5,rtol=1e-5)
            if name=="F1":
                rev=dict(tr[2],exo=tr[2]["exo"][::-1].copy())
                torch.testing.assert_close(net(*collate([rev])[:-1]),net(*collate([tr[2]])[:-1]),atol=1e-5,rtol=1e-5)
        net.train()
        loss=torch.nn.functional.cross_entropy(net(*inp),labels)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        print(f"PASS: {name} parameter count, padding, singleton frames, backward pass.")
    h=torch.randn(1,5,32);m=torch.ones(1,5,dtype=torch.bool)
    torch.testing.assert_close(half_delta(h.flip(1),m),-half_delta(h,m))
    print("PASS: order-aware half-pool reversal.")
if __name__=="__main__": main()
