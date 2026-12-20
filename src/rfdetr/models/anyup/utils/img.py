# ------------------------------------------------------------------------
# Vendored unchanged from AnyUp, file anyup/utils/img.py
# https://github.com/wimmerth/anyup, commit 351807a9c4287368732cc247f26c7c81c9139af4
# "AnyUp: Universal Feature Upsampling", T. Wimmer, P. Truong, M.-J. Rakotosaona, M. Oechsle, F. Tombari,
# B. Schiele, J. E. Lenssen, ICLR 2026 (https://arxiv.org/abs/2510.12764).
# Licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/, copy in LICENSE next to this package).
# Change: this header was added; the code below is the upstream file byte for byte.
# ------------------------------------------------------------------------
import torch

def create_coordinate(h, w, start=0.0, end=1.0, device=None, dtype=None):
    x = torch.linspace(start, end, h, device=device, dtype=dtype)
    y = torch.linspace(start, end, w, device=device, dtype=dtype)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    return torch.stack((xx, yy), -1).view(1, h * w, 2)
