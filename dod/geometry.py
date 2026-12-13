"""PointNeXt-S geometry primitives. CUDA kernels are compiled from memory using NVRTC."""
import ctypes as ct
from functools import lru_cache
import torch

KERNELS=r"""
__device__ float sq(float a){return a*a;}
__device__ float d2(float3 a, float3 b){return sq(a.x-b.x)+sq(a.y-b.y)+sq(a.z-b.z);}
__device__ void reduce(float &v,int &idx) {
    for(int gap=16;gap;gap/=2) {
        float val=__shfl_down_sync(0xffffffff,v,gap);
        int id=__shfl_down_sync(0xffffffff,idx,gap);
        if(val>v||(val==v&&id<idx)){v=val;idx=id;}
    }
}
extern "C" __global__ void sample(const float3 *p, int *out, int n){
    int b=blockIdx.x, i=threadIdx.x;
    p+=b*n; out+=b*(n/2);
    __shared__ float vals[32];
    __shared__ int ids[32], selected;
    __shared__ float3 center;
    float3 x=p[i];
    float best=1e20f;
    if(i==0)selected=0;
    __syncthreads();
    for(int j=0;j<n/2;j++){
        if(i==0){out[j]=selected; center=p[selected];}
        __syncthreads();
        best=fminf(best,d2(x,center));
        float v=best; int id=i;
        reduce(v,id);
        if(!(i%32)){vals[i/32]=v;ids[i/32]=id;}
        __syncthreads();
        if(i<32){
            v=(i<n/32)?vals[i]:-1;
            id=(i<n/32)?ids[i]:n;
            reduce(v,id);
            if(!i)selected=id;
        }
    }
}
extern "C" __global__ void ball(const float3 *p,const float3 *q,int *out,int n,float r2){
    int lane=threadIdx.x&31;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int b=i/(n/2);
    int count=0,first=-1;
    for(int k=0;k<n && count<32;k+=32){
        bool valid=d2(q[i],p[b*n+k+lane])<r2;
        unsigned m=__ballot_sync(0xffffffff,valid);
        if(first<0 && m) first=k+__ffs(m)-1;
        int place=count+__popc(m&((1u<<lane)-1));
        if(valid && place<32)out[i*32+place]=k+lane;
        count+=__popc(m);
    }
    if(lane>=count)out[i*32+lane]=first;
}
extern "C" __global__ void near3(const float3 *p,const float3 *q,int *out,float *weights,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    const float3 x=p[i];
    q+=(i/n)*(n/2);
    float a=1e30f,b=a,c=a;
    int u=0,v=0,w=0;
    for(int j=0;j<n/2;j++){
        float d=d2(x,q[j]);
        if(d<c){
            if(d<b){
                c=b;w=v;
                if(d<a){b=a;v=u;a=d;u=j;}
                else {b=d;v=j;}
            }else {c=d;w=j;}
        }
    }
    out[3*i]=u;out[3*i+1]=v;out[3*i+2]=w;
    a=1.f/(sqrtf(a)+1e-8f);b=1.f/(sqrtf(b)+1e-8f);c=1.f/(sqrtf(c)+1e-8f);
    float norm=a+b+c;
    weights[3*i]=a/norm;weights[3*i+1]=b/norm;weights[3*i+2]=c/norm;
}
"""


def checked(res):
    if int(res[0])!=0:
        raise RuntimeError(res[0])
    return res[1] if len(res)>1 else None


@lru_cache(None)
def cuda_functions():
    from cuda.bindings import nvrtc as nv, driver as dr
    program=checked(nv.nvrtcCreateProgram(KERNELS.encode(),b'geometry.cu',0,[],[]))
    code=nv.nvrtcCompileProgram(program,2,[b'--gpu-architecture=compute_89',b'--fmad=false'])
    if int(code[0]):
        log=b' '*checked(nv.nvrtcGetProgramLogSize(program))
        nv.nvrtcGetProgramLog(program,log)
        raise RuntimeError(log.decode())
    ptx=b' '*checked(nv.nvrtcGetPTXSize(program))
    checked(nv.nvrtcGetPTX(program,ptx))
    module=checked(dr.cuModuleLoadData(ptx))
    checked(nv.nvrtcDestroyProgram(program))
    return {name:checked(dr.cuModuleGetFunction(module,name.encode())) for name in ('sample','ball','near3')}


def launch(name,blocks,threads,*args):
    from cuda.bindings import driver as dr
    stream=dr.CUstream(torch.cuda.current_stream().cuda_stream)
    types=tuple(ct.c_void_p if isinstance(a,torch.Tensor) else ct.c_int if isinstance(a,int) else ct.c_float for a in args)
    values=tuple(a.data_ptr() if isinstance(a,torch.Tensor) else a for a in args)
    checked(dr.cuLaunchKernel(cuda_functions()[name],blocks,1,1,threads,1,1,0,stream,(values,types),0))


def gather(x,idx):
    b,n,c=x.shape
    row=torch.arange(b,device=x.device,dtype=idx.dtype).view([b]+[1]*(idx.ndim-1))
    return x.view(-1,c).index_select(0,(idx+row*n).flatten()).view(*idx.shape,c)


def reference(p,radius):
    b,n,d=p.shape
    assert n>=64
    centers=torch.empty((b,n//2),dtype=torch.int64,device=p.device)
    current=torch.zeros(b,dtype=torch.int64,device=p.device)
    dist=p.new_full((b,n),float('inf'))
    for j in range(n//2):
        centers[:,j]=current
        q=gather(p,current)
        dist=dist.minimum((p-q[:,None]).square().sum(-1))
        current=dist.argmax(-1)
    q=gather(p,centers)
    dist=(p[:,None]-q[:,:,None]).square().sum(-1)
    ids=torch.arange(n,device=p.device).expand_as(dist)
    ball=ids.masked_fill(dist>=radius**2,n).topk(32,largest=False,sorted=True).values
    ball=torch.where(ball==n,ball[:,:,:1],ball)
    indices=dist.transpose(1,2).argsort(stable=True)[:,:,:3]
    weights=(dist.transpose(1,2).gather(2,indices).sqrt()+1e-8).reciprocal()
    return q,centers,ball,indices,weights/weights.sum(-1,keepdim=True)


@torch.no_grad()
def level(p,radius):
    if not p.is_cuda:
        return reference(p,radius)
    b,n,_=p.shape
    assert n in (128,256,512,1024) and p.is_contiguous() and p.dtype==torch.float32 and radius>0
    idx=lambda *dims:torch.empty((b,*dims),device=p.device,dtype=torch.int32)
    centers=idx(n//2)
    launch('sample',b,n,p,centers,n)
    q=gather(p,centers)
    ball=idx(n//2,32)
    launch('ball',b*n//8,128,p,q,ball,n,float(radius**2))
    indices=idx(n,3)
    weights=p.new_empty((b,n,3))
    launch('near3',b*n//128,128,p,q,indices,weights,n)
    return q,centers,ball,indices,weights
