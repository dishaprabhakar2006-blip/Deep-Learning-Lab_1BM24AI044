"""Program 2: NumPy convolution/max-pooling and a CIFAR-10 CNN."""
import argparse
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from torchvision import datasets,transforms
from huggingface_hub import HfApi

def conv2d_numpy(x,kernel,stride=1,padding=0):
    x=np.asarray(x,dtype=float); k=np.asarray(kernel,dtype=float)
    x=np.pad(x,((padding,padding),(padding,padding)))
    h,w=x.shape; kh,kw=k.shape
    oh=(h-kh)//stride+1; ow=(w-kw)//stride+1
    out=np.zeros((oh,ow))
    for i in range(oh):
        for j in range(ow):
            out[i,j]=np.sum(x[i*stride:i*stride+kh,j*stride:j*stride+kw]*k)
    return out

def max_pool2d_numpy(x,pool=2,stride=2):
    x=np.asarray(x); h,w=x.shape
    oh=(h-pool)//stride+1; ow=(w-pool)//stride+1
    out=np.zeros((oh,ow))
    for i in range(oh):
        for j in range(ow):
            out[i,j]=np.max(x[i*stride:i*stride+pool,j*stride:j*stride+pool])
    return out

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1))
        self.classifier=nn.Linear(128,10)
    def forward(self,x): return self.classifier(self.features(x).flatten(1))

def main(a):
    x=np.arange(1,26).reshape(5,5); k=np.ones((3,3))
    print("NumPy convolution stride=1 padding=0:\n",conv2d_numpy(x,k,1,0))
    print("NumPy convolution stride=2 padding=1:\n",conv2d_numpy(x,k,2,1))
    print("NumPy max-pool:\n",max_pool2d_numpy(x))
    api=HfApi()
    try: print("Hugging Face Hub:",api.whoami()["name"] if api.token else "Public Hub access (not logged in)")
    except Exception as e: print("Hub check skipped:",e)
    tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.4914,.4822,.4465),(.247,.243,.261))])
    tr=datasets.CIFAR10("data",train=True,download=True,transform=tf)
    te=datasets.CIFAR10("data",train=False,download=True,transform=tf)
    if a.limit:
        tr=Subset(tr,range(min(a.limit,len(tr)))); te=Subset(te,range(min(2000,len(te))))
    train=DataLoader(tr,batch_size=128,shuffle=True); test=DataLoader(te,batch_size=256)
    device="cuda" if torch.cuda.is_available() else "cpu"; model=SmallCNN().to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.001); loss_fn=nn.CrossEntropyLoss()
    for ep in range(a.epochs):
        model.train(); running=0
        for im,y in train:
            im,y=im.to(device),y.to(device); opt.zero_grad(); loss=loss_fn(model(im),y); loss.backward(); opt.step(); running+=loss.item()
        model.eval(); ok=n=0
        with torch.no_grad():
            for im,y in test:
                im,y=im.to(device),y.to(device); ok+=(model(im).argmax(1)==y).sum().item(); n+=len(y)
        print(f"epoch {ep+1}: mean_train_loss={running/len(train):.4f}, test_accuracy={ok/n:.4f}")
    print("CIFAR-10 CNN run completed on",device)

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--epochs",type=int,default=2); p.add_argument("--limit",type=int,default=10000)
    main(p.parse_args())
