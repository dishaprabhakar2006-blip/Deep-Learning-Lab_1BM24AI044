"""NumPy vanilla RNN, BPTT finite-difference gradient check and MFCC sequence classifier."""
import argparse,os
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
import matplotlib.pyplot as plt
def forward(xs,Wxh,Whh,Why,bh,by):
 h=np.zeros((Whh.shape[0],1)); states=[h]
 for x in xs: h=np.tanh(Wxh@x.reshape(-1,1)+Whh@h+bh.reshape(-1,1)); states.append(h)
 return Why@h+by.reshape(-1,1),states
def loss_grads(xs,target,p):
 Wxh,Whh,Why,bh,by=p; logits,states=forward(xs,*p); probs=np.exp(logits-logits.max()); probs/=probs.sum(); loss=-np.log(probs[target,0]+1e-12)
 dy=probs.copy(); dy[target,0]-=1; dWhy=dy@states[-1].T; dby=dy[:,0]; dh=Why.T@dy
 dWxh=np.zeros_like(Wxh); dWhh=np.zeros_like(Whh); dbh=np.zeros_like(bh)
 for t in reversed(range(len(xs))):
  da=dh[:,0]*(1-states[t+1][:,0]**2); dWxh+=da[:,None]@xs[t][None,:]; dWhh+=da[:,None]@states[t].T; dbh+=da; dh=Whh.T@da[:,None]
 return loss,(dWxh,dWhh,dWhy,dbh,dby),states
def gradient_check():
 rng=np.random.default_rng(3); xs=rng.normal(size=(4,3)); p=[rng.normal(0,.2,s) for s in [(5,3),(5,5),(3,5),(5,),(3,)]]; target=1
 _,grads,states=loss_grads(xs,target,p); eps=1e-5; err=0
 for j,a in enumerate(p):
  for ix in np.ndindex(a.shape):
   old=a[ix]; a[ix]=old+eps; lp=loss_grads(xs,target,p)[0]; a[ix]=old-eps; lm=loss_grads(xs,target,p)[0]; a[ix]=old
   err=max(err,abs((lp-lm)/(2*eps)-grads[j][ix]))
 print(f"Numerical gradient check max absolute error: {err:.3e}")
 plt.figure(); plt.plot([np.linalg.norm(s) for s in states],marker="o"); plt.xlabel("Time step"); plt.ylabel("Hidden-state norm"); plt.title("RNN hidden-state evolution"); plt.savefig("program_5_rnn_bptt/hidden_state.png",dpi=150); plt.close()
 print("Saved hidden-state plot.")
def train_mfcc(path,epochs):
 if not os.path.exists(path):
  print("MFCC file missing:",path); print("Expected NPZ arrays X=(N,T,F), y=(N,) of prepared spoken-digit MFCC sequences."); print("Spoken-digit experiment skipped; no real-data result claimed."); return
 d=np.load(path); X=d["X"].astype("float32"); y=d["y"].astype("int64")
 if X.ndim!=3 or len(X)!=len(y): raise ValueError("X must be (N,T,F) and y must be (N,)")
 split=max(1,int(.8*len(y)))
 if split>=len(y): raise ValueError("Need at least two examples.")
 dev="cuda" if torch.cuda.is_available() else "cpu"; tr=DataLoader(TensorDataset(torch.tensor(X[:split]),torch.tensor(y[:split])),batch_size=32,shuffle=True); te=DataLoader(TensorDataset(torch.tensor(X[split:]),torch.tensor(y[split:])),batch_size=64)
 rnn=nn.GRU(X.shape[2],64,batch_first=True).to(dev); head=nn.Linear(64,len(np.unique(y))).to(dev); opt=torch.optim.Adam(list(rnn.parameters())+list(head.parameters()))
 for ep in range(epochs):
  rnn.train()
  for x,t in tr:
   x,t=x.to(dev),t.to(dev); opt.zero_grad(); out,_=rnn(x); loss=nn.functional.cross_entropy(head(out[:,-1]),t); loss.backward(); opt.step()
  rnn.eval(); good=n=0
  with torch.no_grad():
   for x,t in te:
    x,t=x.to(dev),t.to(dev); out,_=rnn(x); good+=(head(out[:,-1]).argmax(1)==t).sum().item(); n+=len(t)
  print(f"MFCC epoch {ep+1}: test_accuracy={good/n:.4f}")
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("--mfcc",default="data/spoken_digits_mfcc.npz"); p.add_argument("--epochs",type=int,default=10); a=p.parse_args(); gradient_check(); train_mfcc(a.mfcc,a.epochs)
