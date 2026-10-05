"""
3D-DGGAN networks (Kim et al., IEEE JBHI 2024), as reimplemented for this
project.

Moved verbatim out of the original train_local.py so the architecture lives
in one place. Class and attribute names are unchanged on purpose: saved
checkpoints store weights by attribute path (e.g. "net.0.b.0.weight"), so
renaming anything here would make every existing checkpoint unloadable.

Shapes for one 128^3 volume (batch B):

    Encoder3D            (B,1,128,128,128) -> (B,200)          code z_code
    Generator3D          (B,200)           -> (B,1,128,128,128) in [-1,1]
    VolumeDiscriminator  (B,1,128,128,128) -> (B,1)            whole volume
    SlabDiscriminator    (B,n_slab,128,128)-> (B,1)            n_slab adjacent slices as channels
    SliceDiscriminator   (B,3,128,128)     -> (B,1)            a slice + its 2 neighbours

Two generator/encoder families, selected by `arch` (stored in every
checkpoint so loaders rebuild the right one):

    "dggan"     Generator3D + Encoder3D: the base-paper reimplementation.
    "adaptive"  AdaptiveGenerator3D + AdaptiveEncoder3D: about half the
                parameters; the code steers every scale through adaptive
                instance norm, upsampling is resize-then-convolve (no
                transposed-conv checkerboard), and the output is a sum of
                32^3/64^3/128^3 predictions. Same z (200) interface, so the
                training loop, the critics and Q* are unchanged.

Array layout. The .npy volumes are TotalSegmentator RAS arrays: axis 0 is
left-right, axis 1 posterior-anterior, axis 2 inferior-superior. AXIAL slices
are therefore taken along axis 2 (AXIAL_AXIS). The first runs sliced along
axis 0, i.e. sagittally; `axis` arguments below default to that legacy value
only so old code paths reproduce exactly.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

Z_DIM = 200
# Slab depth per organ: the optimal values in the base paper's Table III.
SLABS = {"liver": 28, "spine": 28, "brain": 18}
# Input mixing z = LAMBDA_NOISE * noise + LAMBDA_CODE * E(x): paper Table V.
LAMBDA_NOISE = LAMBDA_CODE = 0.5
# Inferior-superior axis of the RAS arrays (see the module docstring).
AXIAL_AXIS = 2
LEGACY_AXIS = 0


# ------------------------------------------------------------------ blocks
class Conv3dBlock(nn.Module):
    def __init__(s, i, o, k=4, st=2, p=1, norm=True):
        super().__init__()
        L = [nn.Conv3d(i, o, k, st, p, bias=not norm)]
        if norm:
            L.append(nn.InstanceNorm3d(o, affine=True))
        L.append(nn.LeakyReLU(0.2, inplace=True))
        s.b = nn.Sequential(*L)

    def forward(s, x):
        return s.b(x)


class Conv2dBlock(nn.Module):
    def __init__(s, i, o, k=4, st=2, p=1, norm=True):
        super().__init__()
        L = [nn.Conv2d(i, o, k, st, p, bias=not norm)]
        if norm:
            L.append(nn.InstanceNorm2d(o, affine=True))
        L.append(nn.LeakyReLU(0.2, inplace=True))
        s.b = nn.Sequential(*L)

    def forward(s, x):
        return s.b(x)


class Deconv3dBlock(nn.Module):
    def __init__(s, i, o, k=4, st=2, p=1, norm=True, act="relu"):
        super().__init__()
        L = [nn.ConvTranspose3d(i, o, k, st, p, bias=not norm)]
        if norm:
            L.append(nn.InstanceNorm3d(o, affine=True))
        L.append(nn.ReLU(inplace=True) if act == "relu" else nn.Tanh())
        s.b = nn.Sequential(*L)

    def forward(s, x):
        return s.b(x)


# ---------------------------------------------------------------- networks
class Generator3D(nn.Module):
    """z (200) -> 256x4^3 -> five x2 transposed convs -> 1x128^3, tanh."""

    def __init__(s, z_dim=Z_DIM, base=256, out_ch=1):
        super().__init__()
        s.base = base
        s.fc = nn.Linear(z_dim, base * 64)
        s.net = nn.Sequential(
            Deconv3dBlock(base, base // 2), Deconv3dBlock(base // 2, base // 4),
            Deconv3dBlock(base // 4, base // 8), Deconv3dBlock(base // 8, base // 16),
            Deconv3dBlock(base // 16, out_ch, norm=False, act="tanh"))

    def forward(s, z):
        return s.net(s.fc(z).view(-1, s.base, 4, 4, 4))


class Encoder3D(nn.Module):
    """1x128^3 -> five /2 convs -> 256x4^3 -> linear -> z_code (200)."""

    def __init__(s, z_dim=Z_DIM, base=16, in_ch=1):
        super().__init__()
        s.net = nn.Sequential(
            Conv3dBlock(in_ch, base), Conv3dBlock(base, base * 2),
            Conv3dBlock(base * 2, base * 4), Conv3dBlock(base * 4, base * 8),
            Conv3dBlock(base * 8, base * 16))
        s.fc = nn.Linear(base * 16 * 64, z_dim)

    def forward(s, v):
        return s.fc(s.net(v).flatten(1))


class VolumeDiscriminator(nn.Module):
    def __init__(s, in_ch=1, base=16):
        super().__init__()
        s.net = nn.Sequential(
            Conv3dBlock(in_ch, base, norm=False), Conv3dBlock(base, base * 2),
            Conv3dBlock(base * 2, base * 4), Conv3dBlock(base * 4, base * 8),
            Conv3dBlock(base * 8, base * 16))
        s.fc = nn.Linear(base * 16 * 64, 1)

    def forward(s, v):
        return s.fc(s.net(v).flatten(1))


class SlabDiscriminator(nn.Module):
    """2D convolutions over the slab's slices, as in the paper."""

    def __init__(s, in_ch, base=32):
        super().__init__()
        s.net = nn.Sequential(
            Conv2dBlock(in_ch, base, norm=False), Conv2dBlock(base, base * 2),
            Conv2dBlock(base * 2, base * 4), Conv2dBlock(base * 4, base * 8),
            nn.AdaptiveAvgPool2d(1))
        s.fc = nn.Linear(base * 8, 1)

    def forward(s, x):
        return s.fc(s.net(x).flatten(1))


class SliceDiscriminator(nn.Module):
    """A slice with its two neighbours = 3 input channels, per the paper."""

    def __init__(s, in_ch=3, base=32):
        super().__init__()
        s.net = nn.Sequential(
            Conv2dBlock(in_ch, base, norm=False), Conv2dBlock(base, base * 2),
            Conv2dBlock(base * 2, base * 4), Conv2dBlock(base * 4, base * 8),
            nn.AdaptiveAvgPool2d(1))
        s.fc = nn.Linear(base * 8, 1)

    def forward(s, x):
        return s.fc(s.net(x).flatten(1))


# --------------------------------------------------------- adaptive family
class AdaIN3d(nn.Module):
    """Instance norm whose per-channel scale and shift come from the style w,
    so the code can set contrast and brightness at every scale."""

    def __init__(s, ch, w_dim):
        super().__init__()
        s.norm = nn.InstanceNorm3d(ch, affine=False)
        s.style = nn.Linear(w_dim, 2 * ch)
        with torch.no_grad():                    # start close to identity
            s.style.weight.mul_(0.1)
            s.style.bias[:ch].fill_(1.0)
            s.style.bias[ch:].zero_()

    def forward(s, x, w):
        g, b = s.style(w)[:, :, None, None, None].chunk(2, 1)
        return s.norm(x) * g + b


class StyleConv3d(nn.Module):
    """[1x1x1 reduce -> x2 trilinear upsample ->] 3x3x3 conv -> AdaIN -> LReLU.
    Reducing channels before upsampling keeps the 128^3 stage affordable."""

    def __init__(s, cin, cout, w_dim, up=False):
        super().__init__()
        s.up = up
        s.reduce = nn.Conv3d(cin, cout, 1) if up else None
        s.conv = nn.Conv3d(cout if up else cin, cout, 3, 1, 1)
        s.ada = AdaIN3d(cout, w_dim)
        s.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(s, x, w):
        if s.up:
            x = F.interpolate(s.reduce(x), scale_factor=2, mode="trilinear",
                              align_corners=False)
        return s.act(s.ada(s.conv(x), w))


def pixel_shuffle3d(x, r=2):
    """(B, C*r^3, D, H, W) -> (B, C, rD, rH, rW)."""
    b, c, d, h, w = x.shape
    c //= r ** 3
    x = x.view(b, c, r, r, r, d, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4)
    return x.reshape(b, c, d * r, h * r, w * r)


class SubPixelHead3d(nn.Module):
    """64^3 features -> 1x128^3 via a 3x3x3 conv emitting the 8 sub-voxels of
    each voxel, then a 3D pixel shuffle. Initialised with all 8 sub-voxel
    kernels equal (ICNR, Aitken et al. 2017) so it starts as a smooth
    upsampler and cannot begin with a checkerboard. Never materialises a
    multi-channel 128^3 tensor, which is what makes 128^3 output cheap."""

    def __init__(s, cin):
        super().__init__()
        s.conv = nn.Conv3d(cin, 8, 3, 1, 1)
        with torch.no_grad():
            s.conv.weight.copy_(s.conv.weight[:1].repeat(8, 1, 1, 1, 1))
            s.conv.bias.fill_(float(s.conv.bias[0]))

    def forward(s, x):
        return pixel_shuffle3d(s.conv(x))


class AdaptiveGenerator3D(nn.Module):
    """z (200) -> 1x128^3 in [-1,1].

    The code enters twice: a linear layer lays out the 4^3 seed (where things
    are), and a small mapping MLP produces a style w that modulates every
    layer through AdaIN (what they look like at each scale). Output heads at
    32^3, 64^3 and 128^3 are summed after upsampling, so coarse anatomy is
    learned first and finer stages only add residual detail.
    """

    def __init__(s, z_dim=Z_DIM, w_dim=256, ch=(128, 96, 64, 48, 24)):
        super().__init__()
        s.c0 = ch[0]
        s.mapping = nn.Sequential(
            nn.Linear(z_dim, w_dim), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(w_dim, w_dim), nn.LeakyReLU(0.2, inplace=True))
        s.fc = nn.Linear(z_dim, ch[0] * 64)
        s.blocks = nn.ModuleList([
            StyleConv3d(ch[0], ch[0], w_dim),                   # 4
            StyleConv3d(ch[0], ch[1], w_dim, up=True),          # 8
            StyleConv3d(ch[1], ch[1], w_dim),
            StyleConv3d(ch[1], ch[2], w_dim, up=True),          # 16
            StyleConv3d(ch[2], ch[2], w_dim),
            StyleConv3d(ch[2], ch[3], w_dim, up=True),          # 32
            StyleConv3d(ch[3], ch[3], w_dim),
            # one conv at 64^3: a second cost 30% more time for detail the
            # 200-d code cannot carry anyway
            StyleConv3d(ch[3], ch[4], w_dim, up=True)])         # 64
        s.head32 = nn.Conv3d(ch[3], 1, 1)
        s.head64 = nn.Conv3d(ch[4], 1, 1)
        s.head128 = SubPixelHead3d(ch[4])

    def forward(s, z):
        w = s.mapping(z)
        x = s.fc(z).view(-1, s.c0, 4, 4, 4)
        for blk in s.blocks[:7]:
            x = blk(x, w)
        y = s.head32(x)                                          # 32^3
        for blk in s.blocks[7:]:
            x = blk(x, w)
        up = lambda t: F.interpolate(t, scale_factor=2, mode="trilinear",
                                     align_corners=False)
        y = up(y) + s.head64(x)                                  # 64^3
        y = up(y) + s.head128(x)                                 # 128^3
        return torch.tanh(y)


class AdaptiveEncoder3D(nn.Module):
    """1x128^3 -> z_code (200). Same conv stack as Encoder3D but capped at
    128 channels and squeezed to 32 channels before the linear layer, which
    is where Encoder3D holds 3.3 M of its 6.1 M parameters (the part that
    memorises training subjects)."""

    def __init__(s, z_dim=Z_DIM, ch=(16, 32, 64, 128, 128), squeeze=32):
        super().__init__()
        s.net = nn.Sequential(
            Conv3dBlock(1, ch[0]), Conv3dBlock(ch[0], ch[1]),
            Conv3dBlock(ch[1], ch[2]), Conv3dBlock(ch[2], ch[3]),
            Conv3dBlock(ch[3], ch[4]),
            nn.Conv3d(ch[4], squeeze, 1), nn.LeakyReLU(0.2, inplace=True))
        s.fc = nn.Linear(squeeze * 64, z_dim)

    def forward(s, v):
        return s.fc(s.net(v).flatten(1))


ARCHS = ("dggan", "adaptive")


# ---------------------------------------------------------------- sampling
def sample_slab(v, n, axis=LEGACY_AXIS):
    """A random run of n adjacent slices along spatial `axis`, as channels:
    (B,n,H,W). Pass axis=AXIAL_AXIS for axial slabs (see module docstring)."""
    v = v.movedim(2 + axis, 2)
    d = v.shape[2]
    st = int(torch.randint(0, max(d - n, 1), (1,)))
    return v[:, 0, st:st + n].contiguous()


def sample_slice(v, axis=LEGACY_AXIS):
    """A random slice plus its two neighbours along `axis`: (B,3,H,W)."""
    v = v.movedim(2 + axis, 2)
    d = v.shape[2]
    i = int(torch.randint(1, d - 1, (1,)))
    return v[:, 0, i - 1:i + 2].contiguous()


def build_generator(arch="dggan", device="cpu", base_ch=256):
    if arch == "dggan":
        return Generator3D(base=base_ch).to(device), Encoder3D().to(device)
    if arch == "adaptive":
        return AdaptiveGenerator3D().to(device), AdaptiveEncoder3D().to(device)
    raise ValueError(f"unknown arch {arch!r}; choose from {ARCHS}")


def build(organ, device="cpu", base_ch=256, arch="dggan"):
    """All five networks for one organ, moved to `device`."""
    G, E = build_generator(arch, device, base_ch)
    D_vol = VolumeDiscriminator().to(device)
    D_slab = SlabDiscriminator(SLABS[organ]).to(device)
    D_slice = SliceDiscriminator().to(device)
    return G, E, D_vol, D_slab, D_slice


def load_generator(path, device="cpu", which="auto"):
    """G and E from any checkpoint written by training/train.py.

    `which`: "auto" takes the EMA weights when the checkpoint has them (they
    are what validation selected), "raw" the last optimiser weights.
    Checkpoints without an "arch" key are the original dggan family.
    """
    ck = torch.load(path, map_location=device, weights_only=False)
    G, E = build_generator(ck.get("arch", "dggan"), device)
    use_ema = which == "auto" and "G_ema" in ck
    G.load_state_dict(ck["G_ema" if use_ema else "G"])
    E.load_state_dict(ck["E_ema" if use_ema else "E"])
    G.eval()
    E.eval()
    return G, E, ck


@torch.no_grad()
def data_guided_sample(G, E, x, noise=None):
    """How this model generates: z = 0.5 * noise + 0.5 * E(x) for a real
    reference x in [-1,1]. G was never trained on pure N(0, I) input, and
    G(torch.randn(...)) is measurably out of distribution (see
    training/TRAINING_JOURNAL.md, 2026-10-02)."""
    if noise is None:
        noise = torch.randn(x.shape[0], Z_DIM, device=x.device)
    return G(LAMBDA_NOISE * noise + LAMBDA_CODE * E(x))
