"""Choose a common measured workload across the three A40s."""
import math

def allow_next(total, free, resident, peak, ratio):
    # Increment above model residency approximates batch-sized activation memory.
    # Non-PyTorch users are already excluded by mem_get_info. A probe can still OOM.
    return ratio * max(0, peak-resident) + max(2*1024**3, .10*total) <= free

def modes_at(width):
    if width not in (1,2,4,8,16,32):
        raise ValueError(width)
    return {'serial':1,'reuse1':1,**{f'batch{b}':b for b in (2,4,8,16,32) if b<=width},
            **({'bf16guide2':2} if width>=2 else {})}
