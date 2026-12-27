"""Memory-bounded execution of RoMaV2's native local correlation.

The original normalized coordinates and channel reduction are unchanged; only
independent output rows are batched. Third-party source and weights stay intact.
"""
import importlib
import torch
from torch.nn import functional as F


def install_chunked_correlation(rows=32):
    module = importlib.import_module('romav2.local_correlation')
    original = module.native_torch_local_corr
    if module.local_corr is not None:
        raise RuntimeError('This adapter is for the native PyTorch correlation backend')

    def chunked(feature0, feature1, warp, local_window, B, K, c, r, h, w,
                device, padding_mode='zeros', sample_mode='bilinear', dtype=torch.float32):
        result = torch.empty((B,K,h,w), device=device, dtype=dtype)
        for b in range(B):
            for first in range(0,h,rows):
                last=min(h,first+rows)
                with torch.no_grad():
                    coords=(warp[b,first:last,:,None]+local_window[:,None,None]).reshape(1,last-first,w*K,2)
                    sampled=F.grid_sample(feature1[b:b+1],coords,padding_mode=padding_mode,
                                          align_corners=False,mode=sample_mode).reshape(c,last-first,w,K)
                result[b,:,first:last]=((feature0[b,:,first:last,:,None]/(c**.5)*sampled).sum(0).permute(2,0,1))
        return result

    module.native_torch_local_corr=chunked
    return module, original
