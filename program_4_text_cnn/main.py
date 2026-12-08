"""AG News mean embedding baseline vs multi-kernel 1D CNN with gated-convolution extension."""
import argparse,random,re,time
from collections import Counter
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from datasets import load_dataset
def tok(s): return re.findall(r"[a-z0-9]+",s.lower())
class News(Dataset):
 def __init__(self,rows,vocab,n=100): self.rows=rows; self.v=vocab; self.n=n
 def __len__(self): return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i]; ids=[self.v.get(w,1) for w in tok(r["text"])[:self.n]]; ids+= [0]*(self.n-len(ids))
  return torch.tensor(ids),torch.tensor(int(r["label"]))
class MeanModel(nn.Module):
 def __init__(self,v): super().__init__(); self.e=nn.Embedding(v,96,padding_idx=0); self.fc=nn.Linear(96,4)
 def forward(self,x):
  z=self.e(x); mask=(x!=0).unsqueeze(-1); return self.fc((z*mask).sum(1)/mask.sum(1).clamp(min=1))
class MultiCNN(nn.Module):
 def __init__(self,v,gated=True):
  super().__init__(); self.e=nn.Embedding(v,96,padding_idx=0); self.cs=nn.ModuleList([nn.Conv1d(96,64,k,padding=k//2) for k in (2,3,4,5)]); self.gs=nn.ModuleList([nn.Conv1d(96,64,1) for _ in range(4)]) if gated else None; self.fc=nn.Linear(256,4)
 def forward(self,x):
  z=self.e(x).transpose(1,2); outs=[]
  for i,c in enumerate(self.cs):
   h=torch.relu(c(z))[..., :z.shape[-1]]
   if self.gs is not None: h=h*torch.sigmoid(self.gs[i](z))
   outs.append(h.amax(2))
  return self.fc(torch.cat(outs,1))
def main(a):
 random.seed(7); torch.manual_seed(7); ds=load_dataset("fancyzhx/ag_news")
 trrows=ds["train"].select(range(min(a.train_size,len(ds["train"])))); terows=ds["test"].select(range(min(a.test_size,len(ds["test"]))))
 cnt=Counter(w for r in trrows for w in tok(r["text"])); vocab={"<pad>":0,"<unk>":1}; vocab.update({w:i+2 for i,(w,c) in enumerate(cnt.most_common(a.vocab_size-2))})
 tr=DataLoader(News(trrows,vocab),batch_size=128,shuffle=True); te=DataLoader(News(terows,vocab),batch_size=256); dev="cuda" if torch.cuda.is_available() else "cpu"
 for name,m in [("mean_embedding",MeanModel(len(vocab))),("multi_kernel_gated" if not a.no_extension else "multi_kernel",MultiCNN(len(vocab),not a.no_extension))]:
  m.to(dev); opt=torch.optim.Adam(m.parameters(),lr=.001); start=time.time()
  for ep in range(a.epochs):
   m.train()
   for x,y in tr:
    x,y=x.to(dev),y.to(dev); opt.zero_grad(); loss=nn.functional.cross_entropy(m(x),y); loss.backward(); opt.step()
  m.eval(); ok=n=0
  with torch.no_grad():
   for x,y in te:
    x,y=x.to(dev),y.to(dev); ok+=(m(x).argmax(1)==y).sum().item(); n+=len(y)
  print(f"{name}: accuracy={ok/n:.4f}, parameters={sum(p.numel() for p in m.parameters())}, seconds={time.time()-start:.1f}")
 print("Ablation: compare this run with --no-extension. For spelling robustness, separately evaluate a typo-corrupted copy of test text and report it as a distinct condition.")
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("--epochs",type=int,default=2); p.add_argument("--train-size",type=int,default=12000); p.add_argument("--test-size",type=int,default=3000); p.add_argument("--vocab-size",type=int,default=12000); p.add_argument("--no-extension",action="store_true"); main(p.parse_args())
