"""Geometry and edge pooling for DeLA. Inputs and outputs use channels last.

The shared geometry module supplies FPS on CUDA. Edge pooling has a pure
PyTorch implementation and a fused CUDA reduction for FP32 and BF16.
"""
from functools import lru_cache
import ctypes as ct
import os

import torch

from .geometry import checked, gather, launch


@torch.no_grad()
def fps(p):
    """Return a nested FPS order for the first coarsening, starting at row 0."""
    b, n, dim = p.shape
    if dim != 3 or n != 1024 or p.dtype != torch.float32:
        raise ValueError("FPS expects [B,1024,3] float32")
    if p.is_cuda:
        out = torch.empty((b, n // 2), device=p.device, dtype=torch.int32)
        launch('sample', b, n, p.contiguous(), out, n)
        return out.long()
    current = torch.zeros(b, device=p.device, dtype=torch.long)
    rows = torch.arange(b, device=p.device)
    distance = p.new_full((b, n), float('inf'))
    out = torch.empty((b, n // 2), device=p.device, dtype=torch.long)
    for i in range(n // 2):
        out[:, i] = current
        distance = torch.minimum(distance, (p - p[rows, current, None]).square().sum(-1))
        current = distance.argmax(-1)
    return out


@torch.no_grad()
def graphs(p):
    """Build all kNN, restriction and nearest-neighbour lifting maps once.

    Level zero stays in input order. Every coarser level is a prefix of
    the same farthest-first ordering. The 20-NN search includes the center.
    """
    with torch.autocast(p.device.type, enabled=False):
        centers = fps(p)
        b, n, _ = p.shape
        sq = p.square().sum(-1, keepdim=True)
        pair = torch.baddbmm(sq + sq.transpose(1, 2), p, p.transpose(1, 2), alpha=-2)
        full = pair.topk(20, largest=False, sorted=False).indices
        to_centers = pair.gather(2, centers[:, None, :].expand(-1, n, -1))
        del pair
        small = gather(to_centers, centers)
        stages = [(p, full, None)]
        xyz = gather(p, centers)
        for size in (512, 192, 64):
            adj = small[:, :size, :size].topk(20, largest=False, sorted=False).indices
            nearest = to_centers[:, :, :size].argmin(-1)
            stages.append((xyz[:, :size].contiguous(), adj, nearest))
        return centers, stages


def edge_max_reference(x, idx):
    """Gather and take a maximum per point/channel, then subtract the center."""
    return gather(x, idx).max(dim=2).values - x


# Each CUDA thread handles one output (object, point, channel). Read BF16
# from its storage directly, avoiding any dependency on CUDA header files.
# Keep the first maximum to reproduce torch.max(dim=2) under ties.
_SOURCE = r"""
__device__ float unpack(float x) { return x; }
__device__ float unpack(unsigned short x) {
    return __uint_as_float(((unsigned int)x) << 16);
}
template <typename T>
__device__ void reduce_edge(const T *x, const long long *graph, T *value, int *arg,
                            int samples, int n, int channels, int k) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= samples) return;
    const int row = tid / channels;
    const int ch = tid % channels;
    const int base = (row / n) * n * channels + ch;
    const long long *neighbors = graph + row * k;
    int winner = (int)neighbors[0];
    T item = x[base + winner * channels];
    for (int j=1; j<k; ++j) {
        int candidate = (int)neighbors[j];
        T test = x[base + candidate * channels];
        float vf = unpack(test);
        float best = unpack(item);
        if (vf > best || (vf != vf && best == best)) {
            winner = candidate;
            item = test;
        }
    }
    value[tid] = item;
    arg[tid] = winner;
}
extern "C" __global__ void pool_float(const float *x, const long long *graph,
                                    float *value, int *arg, int samples, int n, int c, int k) {
    reduce_edge(x,graph,value,arg,samples,n,c,k);
}
extern "C" __global__ void pool_bfloat(const unsigned short *x, const long long *graph,
                                     unsigned short *value, int *arg, int samples, int n, int c, int k) {
    reduce_edge(x,graph,value,arg,samples,n,c,k);
}
"""


@lru_cache(None)
def _kernels(device):
    from cuda.bindings import nvrtc as nv, driver as dr
    major, minor = torch.cuda.get_device_capability(device)
    arch = f'--gpu-architecture=compute_{major}{minor}'.encode()
    src = checked(nv.nvrtcCreateProgram(_SOURCE.encode(), b'edge_max.cu', 0, [], []))
    try:
        status = nv.nvrtcCompileProgram(src, 1, [arch])
        if int(status[0]):
            msg = b' ' * checked(nv.nvrtcGetProgramLogSize(src))
            checked(nv.nvrtcGetProgramLog(src, msg))
            raise RuntimeError(msg.decode())
        code = b' ' * checked(nv.nvrtcGetPTXSize(src))
        checked(nv.nvrtcGetPTX(src, code))
        module = checked(dr.cuModuleLoadData(code))
    finally:
        checked(nv.nvrtcDestroyProgram(src))
    return {torch.float32: checked(dr.cuModuleGetFunction(module, b'pool_float')),
            torch.bfloat16: checked(dr.cuModuleGetFunction(module, b'pool_bfloat'))}


class _EdgeMax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx):
        from cuda.bindings import driver as dr
        b, n, c = x.shape
        total = x.numel()
        if not 0 < total < 2**31 or idx.numel() >= 2**31:
            raise ValueError("Edge reduction requires a nonempty batch and 32-bit offsets")
        values = torch.empty_like(x)
        arg = torch.empty_like(x, dtype=torch.int32)
        stream = dr.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        params = (x.data_ptr(), idx.data_ptr(), values.data_ptr(), arg.data_ptr(),
                  total, n, c, idx.size(2))
        types = (ct.c_void_p,) * 4 + (ct.c_int,) * 4
        checked(dr.cuLaunchKernel(_kernels(x.device)[x.dtype], (total+255)//256, 1, 1,
                                  256, 1, 1, 0, stream, (params, types), 0))
        ctx.save_for_backward(arg)
        return values.sub_(x)

    @staticmethod
    def backward(ctx, grad):
        arg, = ctx.saved_tensors
        # Accumulate at full precision, including repeated incident edges.
        g = grad.float()
        dx = torch.zeros_like(g).scatter_add_(1, arg.long(), g)
        return dx.sub_(g).to(grad.dtype), None


def edge_max(x, idx):
    """idx is the kNN map from graphs(), with indices local to each shape."""
    if (idx.ndim != 3 or idx.shape[:2] != x.shape[:2] or idx.shape[2] == 0
            or idx.device != x.device or idx.dtype != torch.long):
        raise ValueError("Expected [B,N,K] long neighbour indices on the feature device")
    if (x.is_cuda and x.dtype in (torch.bfloat16, torch.float32)
            and os.environ.get("DELA_NATIVE_POOL") != "1"):
        return _EdgeMax.apply(x.contiguous(), idx.contiguous())
    return edge_max_reference(x.contiguous(), idx)
