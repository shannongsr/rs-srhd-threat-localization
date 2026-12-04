from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_fusion import EventEncoder, event_features


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


class EventDataset(Dataset):
    def __init__(self, frame, vocab): self.frame, self.vocab = frame.reset_index(drop=True), vocab
    def __len__(self): return len(self.frame)
    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        tokens = torch.tensor([self.vocab.encode(row[f"event_{i}"]) for i in range(1, 5)], dtype=torch.long)
        lengths = torch.tensor([max(1, min(48, len(str(row[f"event_{i}"]).split()))) for i in range(1, 5)], dtype=torch.long)
        numeric = torch.tensor([event_features(row[f"event_{i}"]) for i in range(1, 5)], dtype=torch.float32)
        labels = torch.tensor([int(x) for x in str(row.event_labels).split(",")], dtype=torch.long)
        return {"tokens": tokens, "lengths": lengths, "event_types": torch.arange(4), "numeric": numeric, "labels": labels}


class Vocab:
    def __init__(self, frame, max_size=8000):
        counts = {}
        for col in ["event_1", "event_2", "event_3", "event_4"]:
            for text in frame[col].astype(str):
                for tok in text.lower().replace("/", " ").replace(":", " ").split(): counts[tok] = counts.get(tok, 0) + 1
        words = sorted(counts, key=lambda x: (-counts[x], x))[:max_size-2]
        self.itos = ["<pad>", "<unk>"] + words; self.stoi = {w:i for i,w in enumerate(self.itos)}
    def encode(self, text, max_len=48):
        ids = [self.stoi.get(x, 1) for x in str(text).lower().replace("/", " ").replace(":", " ").split()][:max_len]
        return ids + [0] * (max_len - len(ids))


class NodeGraph(nn.Module):
    def __init__(self, dim=64):
        super().__init__(); self.msg1=nn.Linear(dim,dim); self.msg2=nn.Linear(dim,dim)
    def forward(self, x):
        n=x.size(1); a=torch.eye(n,device=x.device)
        for i,w in enumerate([1.0,1.5,1.2]): a[i,i+1]=a[i+1,i]=w
        a[0,2]=a[2,0]=0.4; a[1,3]=a[3,1]=0.4; a=a/a.sum(1,keepdim=True)
        return self.msg2(torch.relu(self.msg1(torch.matmul(a,x))))


class EventFusion(nn.Module):
    def __init__(self, vocab_size, mode, use_structured=True):
        super().__init__(); self.mode=mode; self.event=EventEncoder(vocab_size,64,use_structured)
        self.gru=nn.GRU(64,64,batch_first=True,bidirectional=True); self.temporal=nn.Linear(128,64); self.graph=NodeGraph(64)
        self.gate=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1)); self.head=nn.Sequential(nn.LayerNorm(64),nn.Dropout(.1),nn.Linear(64,3))
    def forward(self,tokens,lengths,event_types,numeric):
        x=self.event(tokens,lengths,event_types,numeric); h,_=self.gru(x); temporal=self.temporal(h); graph=self.graph(x)
        if self.mode=='temporal': z=temporal
        elif self.mode=='graph': z=graph
        elif self.mode=='gated':
            a=torch.sigmoid(self.gate(torch.cat([temporal,graph],-1))); z=a*temporal+(1-a)*graph
        else: raise ValueError(self.mode)
        return self.head(z)


def evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for b in loader:
            q=model(b['tokens'].to(device),b['lengths'].to(device),b['event_types'].to(device),b['numeric'].to(device)).argmax(-1).cpu().numpy()
            ys.extend(b['labels'].numpy().reshape(-1)); ps.extend(q.reshape(-1))
    ys=np.asarray(ys); ps=np.asarray(ps); benign=ys==0
    return {'macro_f1':f1_score(ys,ps,average='macro',zero_division=0),'macro_precision':precision_score(ys,ps,average='macro',zero_division=0),'macro_recall':recall_score(ys,ps,average='macro',zero_division=0),'attack_event_recall':float(((ps==ys)&(ys>0)).sum()/max(1,(ys>0).sum())),'benign_event_fpr':float(((ps!=0)&benign).sum()/max(1,benign.sum()))}


def run(mode, train, valid, test, seed, out):
    seed_all(seed); vocab=Vocab(train); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr=DataLoader(EventDataset(train,vocab),batch_size=32,shuffle=True); va=DataLoader(EventDataset(valid,vocab),batch_size=64); te=DataLoader(EventDataset(test,vocab),batch_size=64)
    model=EventFusion(len(vocab.itos),mode).to(device); counts=train.event_labels.str.split(',').explode().astype(int).value_counts().sort_index().reindex(range(3),fill_value=1).values; w=torch.tensor([counts.sum()/(3*c) for c in counts],dtype=torch.float32,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4); loss=nn.CrossEntropyLoss(weight=w); best=-1; stale=0; best_epoch=0; path=out/f'{mode}_seed{seed}_best.pt'
    for epoch in range(1,101):
        model.train()
        for b in tr:
            opt.zero_grad(set_to_none=True); logits=model(b['tokens'].to(device),b['lengths'].to(device),b['event_types'].to(device),b['numeric'].to(device)); loss(logits.reshape(-1,3),b['labels'].to(device).reshape(-1)).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        score=evaluate(model,va,device)['macro_f1']
        if score>best+1e-4: best,stale,best_epoch=score,0,epoch; torch.save({'model':model.state_dict(),'vocab':vocab.itos},path)
        else: stale+=1
        if epoch>=50 and stale>=10: break
    model.load_state_dict(torch.load(path,map_location=device)['model']); return {'mode':mode,'seed':seed,'best_epoch':best_epoch,'epochs_ran':epoch,**evaluate(model,te,device)}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--modes',nargs='+',default=['temporal','graph','gated']); p.add_argument('--seeds',nargs='+',type=int,default=[42]); a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    train=pd.read_csv(a.data_dir/'train.csv'); valid=pd.read_csv(a.data_dir/'valid.csv'); test=pd.read_csv(a.data_dir/'test.csv'); rows=[]
    for seed in a.seeds:
        for mode in a.modes: print(f'running mode={mode} seed={seed}',flush=True); rows.append(run(mode,train,valid,test,seed,a.output))
    pd.DataFrame(rows).to_csv(a.output/'results.csv',index=False); print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__': main()
