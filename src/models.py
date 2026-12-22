"""ResNet-18 classifier and self-contained ResNet-18 encoder U-Net."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights


class Classifier(nn.Module):
    def __init__(self, regularized=True, pretrained=False):
        super().__init__()
        self.backbone=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        head=nn.Linear(self.backbone.fc.in_features,6)
        self.backbone.fc=nn.Sequential(nn.Dropout(.5),head) if regularized else head
    def forward(self,x): return self.backbone(x)


def conv(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True),nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self,a,skip,b):
        super().__init__(); self.block=conv(a+skip,b)
    def forward(self,x,skip):
        x=F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        return self.block(torch.cat([x,skip],dim=1))


class UNet(nn.Module):
    def __init__(self,pretrained=False):
        super().__init__()
        self.encoder=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        del self.encoder.fc; del self.encoder.avgpool
        self.up4=Up(512,256,256); self.up3=Up(256,128,128)
        self.up2=Up(128,64,64); self.up1=Up(64,64,32)
        self.final=conv(32,16); self.head=nn.Conv2d(16,6,1)
    def forward(self,x):
        e=self.encoder
        a=e.relu(e.bn1(e.conv1(x))); b=e.layer1(e.maxpool(a)); c=e.layer2(b); d=e.layer3(c); z=e.layer4(d)
        z=self.up1(self.up2(self.up3(self.up4(z,d),c),b),a)
        return self.head(self.final(F.interpolate(z,size=x.shape[-2:],mode='bilinear',align_corners=False)))


def build_model(kind,pretrained=False):
    if kind=='unet': return UNet(pretrained)
    if kind in ('baseline','regularized'): return Classifier(kind=='regularized',pretrained)
    raise ValueError(f'Unknown model: {kind}')


def loss_for(kind,logits,target):
    bce=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
    if kind!='unet': return bce.mean()
    p=logits.sigmoid(); pt=torch.where(target.bool(),p,1-p)
    focal=((1-pt).square()*bce).mean()
    dims=(0,2,3)
    dice=(2*(p*target).sum(dims)+1)/(p.sum(dims)+target.sum(dims)+1)
    return focal+1-dice.mean()
