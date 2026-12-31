"""Select only on numerical viability of training. All models keep SDPA and BF16."""
import torch
profiles={'default':(1,1,1,1),'no_cudnn':(0,1,1,1),'flash_math':(0,0,1,1),'math':(0,0,0,1)}
def set_kernel(profile):
 c,e,f,m=map(bool,profiles[profile])
 api=torch.backends.cuda
 for fun,x in [(api.enable_cudnn_sdp,c),(api.enable_mem_efficient_sdp,e),(api.enable_flash_sdp,f),(api.enable_math_sdp,m)]:fun(x)
 assert list(map(bool,profiles[profile]))==[api.cudnn_sdp_enabled(),api.mem_efficient_sdp_enabled(),api.flash_sdp_enabled(),api.math_sdp_enabled()]
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 return profile
