# CT-SGAN — Pesaranghader, Wang, Havaei, DGM4MICCAI 2021, pp. 67–79

**What it does.** Synthesizes CT volumes with critics at two levels: slabs
of adjacent slices and individual slices, which address inter-slice
continuity and in-plane realism with 2D networks.

**Relevance.** 3D-DGGAN inherits both critics and adds a whole-volume
critic and the encoder guidance. Our slab critic follows this design: the
slab's slices enter a 2D network as channels (the first draft of our
manuscript wrongly described 3D convolutions there).
