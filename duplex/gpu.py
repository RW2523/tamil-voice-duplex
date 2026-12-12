"""Set the GPU up before any model weights are read.

A new GPU context needs free blocks of memory of 2 MB and more. Reading a few gigabytes of
weights uses up every such block (the kernel hands the large ones out first), and a process
that then turns to the GPU for the first time is refused: "CUDA error: out of memory" from
cuDevicePrimaryCtxRetain, with 30 GB free. This is what kept the voice server from starting
twelve times in a row on 2026-12-08 and failed the offline tests now and then.

Measured 2026-12-11 with the Indic Parler weights (4 GB): weights first, then the GPU,
failed 6 times of 6; the GPU first, then the weights, worked 4 of 4. So every loader in
this project calls `ready()` before it reads a model.
"""
from __future__ import annotations

_done = False


def ready() -> bool:
    """Creates the GPU context now if there is a GPU. True if models will run on it."""
    global _done
    import torch
    if not torch.cuda.is_available():
        return False
    if not _done:
        torch.zeros(1, device="cuda")
        _done = True
    return True
