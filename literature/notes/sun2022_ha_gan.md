# HA-GAN — Sun et al., IEEE JBHI 26(8):3966–3975, 2022

**What it does.** Hierarchical amortized GAN: trains on a randomly sampled
sub-volume at high resolution together with a low-resolution whole volume,
which keeps memory manageable while generating high-resolution 3D images, and
includes an encoder.

**In 3D-DGGAN's comparison** it ranks second by TOPSIS on spine and brain and
last on liver (published metrics, equal weights).

**Relevance.** A public, encoder-equipped 3D GAN is the natural second
generator on which to demonstrate Q\*-G beyond our own reimplementation; the
revision lists that as future work.
