"""SimpleRNN/LSTM/GRU delayed recall plus packed-sequence IMDb sentiment comparison."""
import argparse,random,time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from datasets import load_dataset
class MemoryNet(nn.Module):
 def __init__(self,kind):
  super().__init__(); self.r=({"rnn":nn.RNN,"lstm":nn.LSTM,"gru":nn.GRU}[kind])(8,64,batch_first=True); self.fc=nn.Linear(64,8)
 def forward(self,x): return self.fc(self.r(x)[0][:,-1])
def memory(a,dev):
 n=a.samples; x=torch.zeros(n,a.length,8); y=torch.randint(0,8,(n,)); x[:,0,:]=nn.functional.one_hot(y,8).float(); x[:,-1,:]=1
 dl=DataLoader(TensorDataset(x,y),batch_size=128,shuffle=True)
 for kind in ("rnn","lstm","gru"):
  m=MemoryNet(kind).to(dev); opt=torch.optim.Adam(m.parameters(),lr=.002); start=time.time()
  for ep in range(a.epochs):
   m.train(); losses=[]
   for xx,yy in dl:
    xx,yy=xx.to(dev),yy.to(dev); opt.zero_grad(); loss=nn.functional.cross_entropy(m(xx),yy); loss.backward(); norm=nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); losses.append(loss.item())
   print(f"{kind} epoch {ep+1}: loss={np.mean(losses):.4f}, clipped_grad_norm={float(norm):.3f}")
  print(f"{kind}: parameters={sum(p.numel() for p in m.parameters())}, seconds={time.time()-start:.1f}")
class Sentiment(nn.Module):
 def __init__(self,v,kind,bidir):
  super().__init__(); self.emb=nn.Embedding(v,96,padding_idx=0); cls={"rnn":nn.RNN,"lstm":nn.LSTM,"gru":nn.GRU}[kind]; self.r=cls(96,64,num_layers=2,batch_first=True,bidirectional=bidir,dropout=.2); self.fc=nn.Linear(128 if bidir else 64,2)
 def forward(self,x,l):
  packed=nn.utils.rnn.pack_padded_sequence(self.emb(x),l.cpu(),batch_first=True,enforce_sorted=False); _,h=self.r(packed); h=h[0] if isinstance(h,tuple) else h
  z=torch.cat((h[-2],h[-1]),1) if self.r.bidirectional else h[-1]; return self.fc(z)
def sentiment(a,dev):
 ds=load_dataset("imdb"); train=ds["train"].select(range(min(a.sentiment_size,len(ds["train"])))); test=ds["test"].select(range(min(a.sentiment_test,len(ds["test"]))))
 def words(s): return [w.strip(".,!?;:\"'()").lower() for w in s.split() if w.strip(".,!?;:\"'()")]
 from collections import Counter
 counts=Counter(w for r in train for w in words(r["text"])); v={"<pad>":0,"<unk>":1}; v.update({w:i+2 for i,(w,c) in enumerate(counts.most_common(a.vocab_size-2))})
 def collate(rows):
  seq=[[v.get(w,1) for w in words(r["text"])[:a.maxlen]] or [1] for r in rows]; lens=torch.tensor([len(s) for s in seq]); x=torch.zeros(len(seq),int(lens.max()),dtype=torch.long)
  for i,s in enumerate(seq): x[i,:len(s)]=torch.tensor(s)
  return x,lens,torch.tensor([int(r["label"]) for r in rows])
 def batches(rows,bs,shuffle):
  ids=np.arange(len(rows))
  if shuffle: np.random.shuffle(ids)
  for st in range(0,len(ids),bs): yield collate([rows[int(i)] for i in ids[st:st+bs]])
 for kind in ("rnn","lstm","gru"):
  m=Sentiment(len(v),kind,a.bidirectional).to(dev); opt=torch.optim.Adam(m.parameters(),lr=.001); start=time.time()
  for ep in range(a.sentiment_epochs):
   m.train()
   for x,l,y in batches(train,64,True):
    x,l,y=x.to(dev),l.to(dev),y.to(dev); opt.zero_grad(); loss=nn.functional.cross_entropy(m(x,l),y); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
  m.eval(); good=n=0
  with torch.no_grad():
   for x,l,y in batches(test,128,False):
    x,l,y=x.to(dev),l.to(dev),y.to(dev); good+=(m(x,l).argmax(1)==y).sum().item(); n+=len(y)
  print(f"IMDb {kind} bidirectional={a.bidirectional}: accuracy={good/n:.4f}, parameters={sum(p.numel() for p in m.parameters())}, seconds={time.time()-start:.1f}")
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("--epochs",type=int,default=3); p.add_argument("--samples",type=int,default=3000); p.add_argument("--length",type=int,default=30)
 p.add_argument("--sentiment",action="store_true"); p.add_argument("--sentiment-size",type=int,default=5000); p.add_argument("--sentiment-test",type=int,default=2000); p.add_argument("--sentiment-epochs",type=int,default=2); p.add_argument("--vocab-size",type=int,default=15000); p.add_argument("--maxlen",type=int,default=200); p.add_argument("--bidirectional",action="store_true")
 a=p.parse_args(); random.seed(4); np.random.seed(4); torch.manual_seed(4); dev="cuda" if torch.cuda.is_available() else "cpu"; memory(a,dev)
 if a.sentiment: sentiment(a,dev)
