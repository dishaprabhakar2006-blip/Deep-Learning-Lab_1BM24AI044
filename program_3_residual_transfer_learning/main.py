"""Residual CNN comparison, pretrained MobileNetV3, feature maps and Grad-CAM."""
import argparse,time
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from torchvision import datasets,transforms,models
import matplotlib.pyplot as plt

class PlainCNN(nn.Module):
 def __init__(self):
  super().__init__(); self.f=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.AdaptiveAvgPool2d(1)); self.fc=nn.Linear(64,10)
 def forward(self,x): return self.fc(self.f(x).flatten(1))
class Block(nn.Module):
 def __init__(self,a,b,s=1):
  super().__init__(); self.c1=nn.Conv2d(a,b,3,s,1,bias=False); self.b1=nn.BatchNorm2d(b); self.c2=nn.Conv2d(b,b,3,1,1,bias=False); self.b2=nn.BatchNorm2d(b); self.skip=nn.Identity() if a==b and s==1 else nn.Sequential(nn.Conv2d(a,b,1,s,bias=False),nn.BatchNorm2d(b))
 def forward(self,x): return torch.relu(self.b2(self.c2(torch.relu(self.b1(self.c1(x)))))+self.skip(x))
class ResidualCNN(nn.Module):
 def __init__(self):
  super().__init__(); self.stem=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU()); self.blocks=nn.Sequential(Block(32,32),Block(32,64,2),Block(64,64)); self.pool=nn.AdaptiveAvgPool2d(1); self.fc=nn.Linear(64,10)
 def forward(self,x): return self.fc(self.pool(self.blocks(self.stem(x))).flatten(1))
def loaders(limit):
 mean,std=(.4914,.4822,.4465),(.247,.243,.261)
 trf=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize(mean,std)])
 tef=transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean,std)])
 tr=datasets.CIFAR10("data",train=True,download=True,transform=trf); te=datasets.CIFAR10("data",train=False,download=True,transform=tef)
 if limit: tr=Subset(tr,range(min(limit,len(tr)))); te=Subset(te,range(min(2000,len(te))))
 return DataLoader(tr,batch_size=128,shuffle=True),DataLoader(te,batch_size=256)
def fit(m,tr,te,epochs,device):
 m.to(device); opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,m.parameters()),lr=.001); start=time.time()
 for ep in range(epochs):
  m.train(); loss_sum=0
  for x,y in tr:
   x,y=x.to(device),y.to(device); opt.zero_grad(); loss=nn.functional.cross_entropy(m(x),y); loss.backward(); opt.step(); loss_sum+=loss.item()
  m.eval(); good=n=0
  with torch.no_grad():
   for x,y in te:
    x,y=x.to(device),y.to(device); good+=(m(x).argmax(1)==y).sum().item(); n+=len(y)
  print(f"epoch {ep+1}: loss={loss_sum/len(tr):.4f}, test_accuracy={good/n:.4f}")
 print(f"elapsed_seconds={time.time()-start:.1f}")
def gradcam(m,loader,device):
 m.eval(); x,y=next(iter(loader)); x=x[:1].to(device); y=y[:1].to(device); layer=m.features[-2] if hasattr(m,"features") else m.blocks[-1]; acts=[]; grads=[]
 h1=layer.register_forward_hook(lambda mod,inp,out:acts.append(out)); h2=layer.register_full_backward_hook(lambda mod,gi,go:grads.append(go[0]))
 m.zero_grad(); m(x)[0,y.item()].backward(); a=acts[0].detach(); g=grads[0].detach().mean((2,3),keepdim=True)
 cam=torch.relu((g*a).sum(1,keepdim=True)); cam=nn.functional.interpolate(cam,(32,32),mode="bilinear",align_corners=False)[0,0].cpu()
 h1.remove(); h2.remove(); plt.figure(); plt.imshow(cam,cmap="inferno"); plt.title("Grad-CAM"); plt.axis("off"); plt.savefig("program_3_residual_transfer_learning/gradcam.png",dpi=150); plt.close()
def main(a):
 d="cuda" if torch.cuda.is_available() else "cpu"; tr,te=loaders(a.limit)
 if a.mode=="compare":
  print("Plain CNN"); p=PlainCNN(); fit(p,tr,te,a.epochs,d)
  print("Residual CNN"); m=ResidualCNN(); fit(m,tr,te,a.epochs,d)
 else:
  m=models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
  for p in m.parameters(): p.requires_grad=False
  if a.mode=="finetune":
   for p in m.features[-2:].parameters(): p.requires_grad=True
  m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,10)
  # CIFAR-10 transforms resized for ImageNet pretrained backbone.
  resize=transforms.Resize((224,224))
  # Rebuild loaders with resize transforms for pretrained model.
  mean,std=(.485,.456,.406),(.229,.224,.225)
  tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize(mean,std)])
  trd=datasets.CIFAR10("data",train=True,download=True,transform=tf); ted=datasets.CIFAR10("data",train=False,download=True,transform=tf)
  if a.limit: trd=Subset(trd,range(min(a.limit,len(trd)))); ted=Subset(ted,range(min(1000,len(ted))))
  tr=DataLoader(trd,batch_size=64,shuffle=True); te=DataLoader(ted,batch_size=128)
  fit(m,tr,te,a.epochs,d)
 gradcam(m,te,d); print("Grad-CAM image saved.")
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("--mode",choices=["compare","frozen","finetune"],default="compare"); p.add_argument("--epochs",type=int,default=2); p.add_argument("--limit",type=int,default=5000); main(p.parse_args())
