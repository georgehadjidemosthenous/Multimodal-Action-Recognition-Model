"""Trainable temporal Exo encoders and fixed 96-d concatenation fusion."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence

MODELS=("F1","F2","F3")
MODALITIES=("exo","mocap","text")

def collate(items):
    b=len(items); t=max(len(d["exo"]) for d in items)
    x=torch.zeros(b,t,512); mask=torch.zeros(b,t,dtype=torch.bool)
    m=torch.empty(b,32); s=torch.empty(b,384); y=torch.empty(b,dtype=torch.long)
    for i,d in enumerate(items):
        n=len(d["exo"])
        x[i,:n]=torch.as_tensor(d["exo"]); mask[i,:n]=True
        m[i]=torch.as_tensor(d["mocap"]); s[i]=torch.as_tensor(d["text"]); y[i]=d["label"]
    return x,mask,m,s,y

def masked_mean(h,mask):
    return h.masked_fill(~mask.unsqueeze(-1),0).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)

def half_delta(h,mask):
    lengths=mask.sum(1,keepdim=True)
    idx=torch.arange(h.shape[1],device=h.device).unsqueeze(0)
    half=lengths//2
    return masked_mean(h,mask & (idx>=lengths-half))-masked_mean(h,mask & (idx<half))

def masked_std(h, mask):
    mean = masked_mean(h, mask)
    var = masked_mean((h - mean.unsqueeze(1)).square(), mask)

    return torch.where(
        var > 0,
        torch.sqrt(var.clamp_min(1e-8)),
        torch.zeros_like(var)
    )

class ExoEncoder(nn.Module):
    def __init__(self,variant):
        super().__init__()
        if variant not in MODELS: raise ValueError(variant)
        self.variant=variant
        # Shared frame bottleneck in all three models. Not pretrained.
        self.frame=nn.Sequential(nn.Linear(512,32),nn.LayerNorm(32),nn.ReLU())
        if variant=="F3":
            self.gru=nn.GRU(32,16,num_layers=1,batch_first=True,bidirectional=True)
            d=32
        else:
            d=64 if variant=="F1" else 96
        self.out=nn.Sequential(nn.Linear(d,32),nn.LayerNorm(32),nn.ReLU(),nn.Dropout(.35))

    def forward(self,x,mask):
        h=self.frame(x)
        h=h.masked_fill(~mask.unsqueeze(-1),0)
        if self.variant=="F3":
            packed=pack_padded_sequence(h,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
            packed_out,_=self.gru(packed)
            q,_=pad_packed_sequence(packed_out,batch_first=True,total_length=h.shape[1])
            pooled=masked_mean(q,mask)
        else:
            parts=[masked_mean(h,mask),masked_std(h,mask)]
            if self.variant=="F2": parts.append(half_delta(h,mask))
            pooled=torch.cat(parts,dim=1)
        return self.out(pooled)

class FusionNet(nn.Module):
    def __init__(self,variant,modalities=MODALITIES):
        super().__init__()
        self.modalities=tuple(m for m in MODALITIES if m in modalities)
        if not self.modalities or set(self.modalities)!=set(modalities): raise ValueError(modalities)
        if "exo" in self.modalities: self.exo=ExoEncoder(variant)
        # M3 cached embeddings are already 32-d, LayerNorm + ReLU applied.
        if "mocap" in self.modalities: self.mocap=nn.Dropout(.35)
        if "text" in self.modalities:
            self.text=nn.Sequential(nn.Linear(384,32),nn.LayerNorm(32),nn.ReLU(),nn.Dropout(.35))
        self.head=nn.Sequential(nn.Linear(32*len(self.modalities),32),
            nn.LayerNorm(32),nn.ReLU(),nn.Dropout(.35),nn.Linear(32,8))

    def forward(self,x,mask,m,s):
        parts=[]
        if "exo" in self.modalities: parts.append(self.exo(x,mask))
        if "mocap" in self.modalities: parts.append(self.mocap(m))
        if "text" in self.modalities: parts.append(self.text(s))
        return self.head(torch.cat(parts,dim=1))
