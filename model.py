"""PointNet-style part segmentation with category and local geometry variants."""
import math
import torch
from torch import nn
from data import NAMES, PARTS

def block(a,b):
    return nn.Sequential(nn.Conv1d(a,b,1,bias=False), nn.BatchNorm1d(b), nn.ReLU())

class PartNet(nn.Module):
    def __init__(self, normals=False, variant='conditioned'):
        super().__init__()
        self.variant = variant
        self.local = nn.Sequential(block(6 if normals else 3,64),block(64,128))
        self.global_net = nn.Sequential(block(128,256),block(256,512))
        self.category = nn.Embedding(16,64)
        self.film = nn.Linear(64,256) if variant == 'conditioned' else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.head = nn.Sequential(block(128+(1024 if self.film is not None else 512)+64,256),nn.Dropout(.3),block(256,128),nn.Conv1d(128,50,1))
        mask = torch.zeros(16,50,dtype=torch.bool)
        for i,name in enumerate(NAMES): mask[i,PARTS[name]] = True
        self.register_buffer('valid_parts',mask)

    def encode_local(self,x):
        return self.local(x)

    def forward(self,x,category):
        local = self.encode_local(x)
        glob = self.global_net(local)
        pooled = glob.amax(2,keepdim=True)
        cat = self.category(category)
        if self.film is not None:
            gamma,beta = self.film(cat).chunk(2,dim=1)
            local = local*(1+gamma.unsqueeze(2))+beta.unsqueeze(2)
            pooled = torch.cat([pooled,glob.mean(2,keepdim=True)],1)
        logits = self.head(torch.cat([local,pooled.expand(-1,-1,x.shape[2]),cat.unsqueeze(2).expand(-1,-1,x.shape[2])],1))
        return logits.masked_fill(~self.valid_parts[category].unsqueeze(2),-1e4)

class LocalGeometryPartNet(PartNet):
    """Static XYZ kNN, learned edge features, and nested 8/24-neighbor pooling.

    Inspired by EdgeConv; this is not a full dynamic-feature-graph DGCNN.
    The original global/category architecture and its state keys are preserved.
    """
    def __init__(self,normals=False):
        super().__init__(normals,'conditioned')
        self.variant='local_geometry'
        channels=6 if normals else 3
        self.edge=nn.Sequential(
            nn.Conv2d(channels*2+1,32,1,bias=False),nn.BatchNorm2d(32),nn.ReLU(),
            nn.Conv2d(32,64,1,bias=False),nn.BatchNorm2d(64),nn.ReLU())
        self.geometry_fusion=nn.Sequential(nn.Conv1d(128,128,1,bias=False),nn.BatchNorm1d(128))
        nn.init.zeros_(self.geometry_fusion[-1].weight)

    def encode_local(self,x):
        batch,channels,n=x.shape
        if n<2: raise ValueError('Local geometry requires at least two points')
        k=min(24,n-1)
        points=x.transpose(1,2).contiguous()
        with torch.no_grad():
            distances=torch.cdist(points[:,:,:3],points[:,:,:3])
            distances.diagonal(dim1=1,dim2=2).fill_(float('inf'))
            indices=distances.topk(k,dim=-1,largest=False,sorted=True).indices
        neighbors=points[torch.arange(batch,device=x.device)[:,None,None],indices]
        center=points.unsqueeze(2).expand(-1,-1,k,-1)
        relative=neighbors-center
        radius=relative[:,:,:,:3].norm(dim=-1,keepdim=True)
        edges=torch.cat([center,relative,radius],dim=-1).permute(0,3,1,2).contiguous()
        features=self.edge(edges)
        multiscale=torch.cat([features[:,:,:,:min(8,k)].amax(-1),features.amax(-1)],dim=1)
        return self.local(x)+self.geometry_fusion(multiscale)

def build_model(normals=False,variant='conditioned'):
    if variant=='local_geometry': return LocalGeometryPartNet(normals)
    if variant not in ('baseline','conditioned'): raise ValueError(f'Unknown variant: {variant}')
    return PartNet(normals,variant)


class ProbabilityEnsemble(nn.Module):
    """Equal-weight average of per-point posteriors on one shared input cloud."""
    def __init__(self, models):
        super().__init__()
        self.members = nn.ModuleList(models)
        if not self.members:
            raise ValueError("An ensemble needs at least one model")

    def forward(self, points, categories):
        log_probs = [model(points, categories).log_softmax(dim=1) for model in self.members]
        return torch.logsumexp(torch.stack(log_probs), dim=0) - math.log(len(self.members))
