# ------------------------------------------------------------------------
# Vendored unchanged from AnyUp, file anyup/layers/__init__.py
# https://github.com/wimmerth/anyup, commit 351807a9c4287368732cc247f26c7c81c9139af4
# "AnyUp: Universal Feature Upsampling", T. Wimmer, P. Truong, M.-J. Rakotosaona, M. Oechsle, F. Tombari,
# B. Schiele, J. E. Lenssen, ICLR 2026 (https://arxiv.org/abs/2510.12764).
# Licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/, copy in LICENSE next to this package).
# Change: this header was added; the code below is the upstream file byte for byte.
# ------------------------------------------------------------------------
from .convolutions import ResBlock
from .feature_unification import LearnedFeatureUnification
from .attention import setup_cross_attention_block
from .positional_encoding import RoPE