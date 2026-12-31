"""Microbatch one rank. Clip, reduce and step only after this function returns."""
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

def accumulate(items, forward, global_count, micro=1):
    assert micro>0 and items and global_count>=len(items)
    scores=[]
    total=None
    for pos in range(0,len(items),micro):
        z,y=forward(items[pos:pos+micro])
        assert z.dtype==torch.float32 and z.requires_grad and z.shape==y.shape
        loss=binary_cross_entropy_with_logits(z,y,reduction='sum')/global_count
        assert torch.isfinite(loss)
        loss.backward()
        total=loss.detach() if total is None else total+loss.detach()
        scores.append(z.detach())
    return torch.cat(scores),total
