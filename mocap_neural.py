"""Small PointNet encoders for M2/M3/M4; imported only for neural experiments."""
import random
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler


def collate(items):
    # Dynamic batch padding in both time and number of points.
    B = len(items)
    T = max(len(c["points"]) for c in items)
    P = max(len(p) for c in items for p in c["points"])
    x = torch.zeros(B,T,P,7)
    marker = torch.zeros(B,T,P,dtype=torch.bool)
    frame = torch.zeros(B,T,dtype=torch.bool)
    glob = torch.zeros(B,T,7)
    duration = torch.zeros(B,1)
    labels = torch.zeros(B,dtype=torch.long)
    for i,c in enumerate(items):
        t = len(c["points"])
        frame[i,:t] = True
        glob[i,:t] = torch.as_tensor(c["global_features"],dtype=torch.float32)
        duration[i,0] = float(c["duration"])
        labels[i] = int(c["label"])
        for j,p in enumerate(c["points"]):
            n = len(p)
            x[i,j,:n] = torch.from_numpy(p)
            marker[i,j,:n] = True
    return x,marker,frame,glob,duration,labels


def masked_mean(x, mask, dim):
    m = mask.unsqueeze(-1)
    return x.masked_fill(~m,0).sum(dim=dim) / m.sum(dim=dim).clamp_min(1)


def masked_max(x, mask, dim):
    m = mask.unsqueeze(-1)
    v = x.masked_fill(~m,torch.finfo(x.dtype).min).amax(dim=dim)
    return torch.where(mask.any(dim=dim).unsqueeze(-1),v,torch.zeros_like(v))


class MocapNet(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in ("M2","M3","M4"):
            raise ValueError(variant)
        self.variant = variant
        self.point = nn.Sequential(nn.Linear(7,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU())
        self.frame = nn.Sequential(nn.Linear(128+7,32),nn.LayerNorm(32),nn.ReLU())
        if variant == "M4":
            self.gru = nn.GRU(32,32,num_layers=1,batch_first=True,bidirectional=True)
            pooled = 64  # masked temporal mean of 64-dimensional contextual embeddings
        elif variant == "M3":
            pooled = 96  # 32-dimensional mean, max and half difference
        else:
            pooled = 64  # mean + max
        self.embedding = nn.Sequential(nn.Linear(pooled+1,32),nn.LayerNorm(32),nn.ReLU(),nn.Dropout(0.35))
        self.classifier = nn.Linear(32,8)

    def encode(self,x,marker,frame,glob,duration):
        h = self.point(x)
        spatial = torch.cat([masked_mean(h,marker,2),masked_max(h,marker,2)],dim=-1)
        h = self.frame(torch.cat([spatial,glob],dim=-1))
        h = h.masked_fill(~frame.unsqueeze(-1),0)
        lengths = frame.sum(1)
        if self.variant == "M4":
            packed = pack_padded_sequence(h,lengths.cpu(),batch_first=True,enforce_sorted=False)
            q,_ = self.gru(packed)
            q,_ = pad_packed_sequence(q,batch_first=True,total_length=h.shape[1])
            pooled = masked_mean(q,frame,1)
        else:
            parts = [masked_mean(h,frame,1),masked_max(h,frame,1)]
            if self.variant == "M3":
                # First and last equal-size halves, ignoring middle when odd; T=1 => zero delta.
                idx = torch.arange(h.shape[1],device=h.device).unsqueeze(0)
                half = lengths.unsqueeze(1)//2
                first = frame & (idx < half)
                last = frame & (idx >= lengths.unsqueeze(1)-half)
                parts.append(masked_mean(h,last,1)-masked_mean(h,first,1))
            pooled = torch.cat(parts,dim=-1)
        return self.embedding(torch.cat([pooled,duration],dim=-1))

    def forward(self,x,marker,frame,glob,duration):
        return self.classifier(self.encode(x,marker,frame,glob,duration))


def fit_predict(variant,clips,y,tr,va,epochs,batch_size,seed,device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(),4))
    else:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    # Fit dataset-level scalers only on training clips, never validation.
    # Frame rows weighted inversely by clip length so long clips do not dominate.
    frame_rows = np.concatenate([clips[i]["global_features"] for i in tr])
    frame_weights = np.concatenate([np.full(len(clips[i]["points"]),1/len(clips[i]["points"])) for i in tr])
    gscale = StandardScaler().fit(frame_rows,sample_weight=frame_weights)
    dscale = StandardScaler().fit(np.asarray([clips[i]["duration"] for i in tr]).reshape(-1,1))

    def items(indices):
        return [dict(points=clips[i]["points"],
                     global_features=gscale.transform(clips[i]["global_features"]).astype(np.float32),
                     duration=dscale.transform([[clips[i]["duration"]]])[0,0],label=y[i]) for i in indices]

    gen = torch.Generator().manual_seed(seed)
    train = DataLoader(items(tr),batch_size=batch_size,shuffle=True,generator=gen,
                       collate_fn=collate,num_workers=0)
    valid = DataLoader(items(va),batch_size=batch_size,shuffle=False,collate_fn=collate,num_workers=0)
    model = MocapNet(variant).to(device)
    counts = np.bincount(y[tr],minlength=8)
    weights = torch.tensor(len(tr)/(8*counts),dtype=torch.float32,device=device)
    # Use mean of per-sample weighted CE, rather than normalize weights separately per batch.
    criterion = nn.CrossEntropyLoss(weight=weights,reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.001)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in train:
            *inputs, labels = [a.to(device) for a in batch]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(*inputs),labels).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.0)
            optimizer.step()
            total += loss.item()*len(labels)
        if (epoch+1) % 10 == 0 or epoch+1 == epochs:
            print(f"  {variant} epoch {epoch+1}/{epochs}: train loss {total/len(tr):.4f}",flush=True)
    # Fixed budget, no outer validation early stopping or checkpoint selection.
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in valid:
            *inputs,_ = [a.to(device) for a in batch]
            probs.append(model(*inputs).softmax(dim=1).cpu().numpy())
    return np.concatenate(probs), sum(p.numel() for p in model.parameters() if p.requires_grad)
