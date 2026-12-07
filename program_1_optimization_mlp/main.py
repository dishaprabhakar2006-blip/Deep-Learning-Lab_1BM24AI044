"""Program 1: optimization, regularization and plain/residual MLPs on Fashion-MNIST."""
import argparse, copy, random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

class PlainMLP(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784,256), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(256,128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128,10))
    def forward(self,x): return self.net(x)

class ResidualMLP(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.input = nn.Sequential(nn.Flatten(), nn.Linear(784,256), nn.ReLU())
        self.block = nn.Sequential(nn.Linear(256,256), nn.ReLU(),
                                   nn.Dropout(dropout), nn.Linear(256,256))
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(256,10))
    def forward(self,x):
        h=self.input(x); return self.head(h+self.block(h))

def loaders(batch_size, limit, augment=False):
    tf=transforms.Compose(([transforms.RandomAffine(0,translate=(.08,.08))] if augment else [])+
                          [transforms.ToTensor(), transforms.Normalize((.2860,),(.3530,))])
    test_tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.2860,),(.3530,))])
    train=datasets.FashionMNIST("data",train=True,download=True,transform=tf)
    test=datasets.FashionMNIST("data",train=False,download=True,transform=test_tf)
    if limit:
        train=Subset(train,range(min(limit,len(train))))
        test=Subset(test,range(min(max(1000,limit//5),len(test))))
    return DataLoader(train,batch_size=batch_size,shuffle=True),DataLoader(test,batch_size=512)

def run(args):
    seed_everything(); device="cuda" if torch.cuda.is_available() else "cpu"
    train,test=loaders(args.batch_size,args.limit,args.augment)
    model=(ResidualMLP if args.residual else PlainMLP)(args.dropout).to(device)
    if args.optimizer=="sgd": opt=torch.optim.SGD(model.parameters(),lr=args.lr)
    elif args.optimizer=="momentum": opt=torch.optim.SGD(model.parameters(),lr=args.lr,momentum=.9)
    elif args.optimizer=="adam": opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    else: opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    sched=torch.optim.lr_scheduler.StepLR(opt,step_size=max(1,args.epochs//2),gamma=.3) if args.schedule else None
    loss_fn=nn.CrossEntropyLoss(); best=0.; best_state=copy.deepcopy(model.state_dict()); stale=0
    for epoch in range(args.epochs):
        model.train(); total=correct=seen=0
        for x,y in train:
            x,y=x.to(device),y.to(device); opt.zero_grad()
            loss=loss_fn(model(x),y); loss.backward(); opt.step()
            total+=loss.item()*len(y); correct+=(model(x).argmax(1)==y).sum().item(); seen+=len(y)
        model.eval(); val_ok=val_n=0
        with torch.no_grad():
            for x,y in test:
                x,y=x.to(device),y.to(device); val_ok+=(model(x).argmax(1)==y).sum().item(); val_n+=len(y)
        acc=val_ok/val_n; print(f"epoch {epoch+1}: train_loss={total/seen:.4f} train_acc={correct/seen:.3f} test_acc={acc:.3f} lr={opt.param_groups[0]['lr']:.5g}")
        if acc>best: best=acc; best_state=copy.deepcopy(model.state_dict()); stale=0
        else: stale+=1
        if sched: sched.step()
        if args.early_stop and stale>=2: print("Early stopping"); break
    model.load_state_dict(best_state); print(f"Best test accuracy: {best:.4f} on {device}")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=3); p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--limit",type=int,default=12000,help="subset size; use 0 for full Fashion-MNIST")
    p.add_argument("--optimizer",choices=["sgd","momentum","adam","adamw"],default="adam")
    p.add_argument("--lr",type=float,default=.001); p.add_argument("--weight-decay",type=float,default=1e-4)
    p.add_argument("--dropout",type=float,default=.25); p.add_argument("--augment",action="store_true")
    p.add_argument("--schedule",action="store_true"); p.add_argument("--early-stop",action="store_true")
    p.add_argument("--residual",action="store_true")
    run(p.parse_args())
