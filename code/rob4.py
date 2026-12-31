"""rob4.py - robot video world models and video / latent action policies, first-pass check (S-train).

    python p4/rob4.py --model irasim
    # world models: irasim vid2world ctrl_world genie
    # policies:     unipi vidman vpp mimicvideo worldvla cot_vla discrete_diffusion_vla dreamvla univla cogact
Data: data/p4_rob.npz (LIBERO-Spatial demonstrations, 64 x 64, 10 tasks, every 10th episode = val) and the shared tokenizers of prep_p4rob.py.
One present frame, 8 future frames 2 steps apart, 16 actions. The instruction enters as the task number (no language model here).
World models: recorded actions given, metric PSNR of the 8 predicted val frames; reference = the present frame repeated
(genie has no action input: latent actions come from the true frames, reference = random latent actions).
Policies: metric mean absolute error of the 16 normalised val actions, lower is better; reference = the mean action. Open loop only: this is not a
success rate. Pass: loss decreased and better than the reference. Networks of 5-15 M parameters trained from scratch: compact
re-implementations of the main idea of each paper, not the authors' code or weights.
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p4common import DATA, finish, gpu_note, guarded, loss_decreased, make_run, seed
from prep_p4rob import ImgAE

NOTES = {
    "irasim": "IRASim (Zhu et al. 2024): diffusion transformer over the video latents, every frame conditioned on its own action (frame-level "
              "adaptive normalisation)",
    "vid2world": "Vid2World (Huang et al. 2025): video diffusion model made causal, own noise level per frame, frame-wise action guidance, "
                 "autoregressive roll-out",
    "ctrl_world": "Ctrl-World (Guo et al. 2025): joint prediction of both cameras, sparse memory frames from the past and frame-level "
                  "action conditioning",
    "genie": "Genie (Bruce et al. 2024): latent action model with 8 discrete actions learned from video alone, masked-token dynamics model",
    "unipi": "UniPi (Du et al. 2023): task-conditioned video diffusion plans the future frames, an inverse dynamics model reads the actions from them",
    "vidman": "VidMan (Wen et al. 2024): first stage video diffusion, second stage the same network as an implicit inverse dynamics model with "
              "layer-wise adapters, actions in one pass",
    "vpp": "Video Prediction Policy (Hu et al. 2025): features of a single denoising step of a video model, condensed by learned queries, "
           "condition a diffusion action head",
    "mimicvideo": "mimic-video (2025): flow-matching video backbone stopped at a high noise level, a flow-matching action decoder reads its hidden "
                  "states",
    "worldvla": "WorldVLA (Cen et al. 2025): one autoregressive token model for actions (from the image) and future images (from image + action), "
                "actions masked from each other",
    "cot_vla": "CoT-VLA (Zhao et al. 2025): tokens of a visual sub-goal are generated first, then the action tokens, in one causal token model",
    "discrete_diffusion_vla": "Discrete Diffusion VLA (Liang et al. 2025): action tokens are filled in by masked discrete diffusion, easy tokens "
                              "first, with re-masking of uncertain ones",
    "dreamvla": "DreamVLA (Zhang et al. 2025): queries predict compact world knowledge (moving region, future features) that conditions a diffusion "
                "action head; the queries do not see each other. Workshop: no depth branch",
    "univla": "UniVLA (Bu et al. 2025): task-centric latent action tokens learned from video features, policy in the latent space, small decoder "
              "to robot actions",
    "cogact": "CogACT (Li et al. 2024): a cognition feature conditions a diffusion transformer over the action chunk, averaging of similar predictions. "
              "Workshop: ensemble over 4 samples weighted by similarity",
}
WM = ("irasim", "vid2world", "ctrl_world", "genie")
VQ = ("genie", "worldvla", "cot_vla")
TWO = ("vidman", "vpp", "mimicvideo", "univla")                                    # two training stages, half of the steps each
D, H, NA, BIN = 256, 8, 16, 64
EXTRA = None                                                                        # hook of rob4c.py: further inputs of a batch


def mlp(i, o, h=D):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


def temb(t, d=D):
    f = torch.exp(torch.linspace(0, 7, d // 2, device=t.device))
    return torch.cat([(t[..., None] * f).sin(), (t[..., None] * f).cos()], -1)


class Block(nn.Module):
    """adaLN transformer block; optional cross-attention"""
    def __init__(self, cross=False):
        super().__init__()
        self.a, self.n1, self.n2 = nn.MultiheadAttention(D, 8, batch_first=True), nn.LayerNorm(D, elementwise_affine=False), nn.LayerNorm(D, elementwise_affine=False)
        self.f, self.c = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D)), nn.Linear(D, 6 * D)
        nn.init.zeros_(self.c.weight)
        nn.init.constant_(self.c.bias, 0.0)
        with torch.no_grad():
            self.c.bias[2 * D:3 * D] = 1
            self.c.bias[5 * D:] = 1
        if cross:
            self.x, self.n3 = nn.MultiheadAttention(D, 8, batch_first=True), nn.LayerNorm(D)
        self.cross = cross

    def forward(self, h, c, mask=None, mem=None):
        """c [B 1|N D] condition"""
        s1, b1, g1, s2, b2, g2 = self.c(F.silu(c)).chunk(6, -1)
        q = self.n1(h) * (1 + s1) + b1
        h = h + g1 * self.a(q, q, q, attn_mask=mask, need_weights=False)[0]
        if self.cross:
            h = h + self.x(self.n3(h), mem, mem, need_weights=False)[0]
        return h + g2 * self.f(self.n2(h) * (1 + s2) + b2)


class Video(nn.Module):
    """space / time transformer over latents [B L 64 k]; c [B L D] condition per frame"""
    def __init__(self, k=16, o=16, n=6, causal=False, frames=H + 1, tokens=64):
        super().__init__()
        self.i, self.ps, self.pt = nn.Linear(k, D), nn.Parameter(torch.randn(1, 1, tokens, D) * 0.02), nn.Parameter(torch.randn(1, frames, 1, D) * 0.02)
        self.s, self.t = nn.ModuleList([Block() for _ in range(n)]), nn.ModuleList([Block() for _ in range(n)])
        self.o, self.causal = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, o)), causal

    def forward(self, z, c, keep=False, embedded=False):
        B, L, N = z.shape[:3]
        h, hs = (z if embedded else self.i(z)) + self.ps + self.pt[:, :L], []
        m = torch.triu(torch.ones(L, L, dtype=torch.bool, device=z.device), 1) if self.causal else None
        for s, t in zip(self.s, self.t):
            h = s(h.flatten(0, 1), c.flatten(0, 1)[:, None]).view(B, L, N, D)
            h = t(h.transpose(1, 2).flatten(0, 1), c.repeat_interleave(N, 0), m).view(B, N, L, D).transpose(1, 2)
            hs.append(h)
        return (self.o(h).float(), hs) if keep else self.o(h).float()


class ActHead(nn.Module):
    """flow-matching transformer over the action chunk; mem = condition tokens"""
    def __init__(self, n=4):
        super().__init__()
        self.i, self.p, self.t = nn.Linear(7, D), nn.Parameter(torch.randn(1, NA, D) * 0.02), mlp(D, D)
        self.b, self.o = nn.ModuleList([Block(True) for _ in range(n)]), nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 7))

    def forward(self, x, t, mem):
        h, c = self.i(x) + self.p, self.t(temb(t))[:, None]
        for b in self.b:
            h = b(h, c, None, mem)
        return self.o(h).float()

    def loss(self, a, mem):
        t, n = 1 - torch.rand(len(a), device=a.device) ** (1 / 1.5), torch.randn_like(a)                          # noisy steps more often, as in pi0
        return F.mse_loss(self((1 - t[:, None, None]) * n + t[:, None, None] * a, t, mem), a - n)

    def sample(self, mem, steps=10):
        x = torch.randn(len(mem), NA, 7, device=mem.device)
        for i in range(steps):
            x = x + self(x, torch.full((len(mem),), i / steps, device=mem.device), mem) / steps
        return x


class Token(nn.Module):
    """transformer over one token sequence with an attention mask"""
    def __init__(self, vocab, length, n=8):
        super().__init__()
        self.e, self.p = nn.Embedding(vocab, D), nn.Parameter(torch.randn(1, length, D) * 0.02)
        self.b, self.o = nn.ModuleList([Block() for _ in range(n)]), nn.Sequential(nn.LayerNorm(D), nn.Linear(D, vocab))

    def forward(self, k, c, mask, feat=None):
        h = self.e(k) + self.p[:, :k.shape[1]]
        if feat is not None:
            h = h + feat
        for b in self.b:
            h = b(h, c[:, None], mask)
        return self.o(h).float()


class Net(nn.Module):
    def __init__(self, m, ntask, pre=True):
        super().__init__()
        self.m, self.task = m, nn.Embedding(ntask, D)
        self.te = mlp(D, D)
        self.ph = 0                                                                                         # training phase, set by main
        if m in ("irasim", "vid2world", "ctrl_world"):
            v = 2 if m == "ctrl_world" else 1
            self.ae_ = mlp(14, D)
            self.net = Video(causal=m == "vid2world", frames=H + 1 + (2 if m == "ctrl_world" else 0), tokens=64 * v, n=6)
            self.drop = nn.Parameter(torch.zeros(D))
        if m in ("unipi", "vidman", "vpp", "mimicvideo"):
            self.net = Video()
        if m == "unipi":
            self.idm = nn.Sequential(nn.Conv2d(32, 128, 3, 1, 1), nn.SiLU(), nn.Conv2d(128, 128, 3, 2, 1), nn.SiLU(), nn.Flatten(), nn.Linear(2048, D), nn.SiLU(),
                                     nn.Linear(D, 14))
        if m == "vidman":
            self.ad = nn.ModuleList([nn.MultiheadAttention(D, 8, batch_first=True) for _ in range(6)])
            self.gate, self.q, self.ao = nn.Parameter(torch.zeros(6)), nn.Parameter(torch.randn(1, NA, D) * 0.02), mlp(D, 7)
            self.an = nn.ModuleList([nn.LayerNorm(D) for _ in range(6)])
        if m == "vpp":
            self.q, self.vf = nn.Parameter(torch.randn(1, 32, D) * 0.02), nn.ModuleList([Block(True) for _ in range(2)])
        if m in ("vpp", "mimicvideo", "dreamvla", "cogact"):
            self.head = ActHead(6 if m == "cogact" else 4)
        if m == "mimicvideo":
            self.mp = nn.Linear(D, D)
        if m in ("dreamvla", "cogact", "discrete_diffusion_vla", "univla"):                                      # image + task encoder
            self.i, self.pi = nn.Linear(16, D), nn.Parameter(torch.randn(1, 128, D) * 0.02)
        if m == "dreamvla":
            self.q = nn.Parameter(torch.randn(1, 64 + 64 + 8, D) * 0.02)
            self.b = nn.ModuleList([Block() for _ in range(8)])
            self.dyn, self.sem = nn.Linear(D, 1), nn.Linear(D, 128)
        if m == "cogact":
            self.q, self.b = nn.Parameter(torch.randn(1, 1, D) * 0.02), nn.ModuleList([Block() for _ in range(8)])
        if m == "discrete_diffusion_vla":
            self.at, self.ap = nn.Embedding(BIN + 1, D), nn.Parameter(torch.randn(1, NA * 7, D) * 0.02)
            self.b, self.o = nn.ModuleList([Block() for _ in range(8)]), nn.Sequential(nn.LayerNorm(D), nn.Linear(D, BIN))
        if m == "univla":
            self.fe = nn.ModuleList([Block() for _ in range(3)])                                                  # latent action encoder
            self.fi, self.lq, self.tq = nn.Linear(128, D), nn.Parameter(torch.randn(1, 8, D) * 0.02), nn.Parameter(torch.randn(1, 64, D) * 0.02)
            self.zd, self.fd, self.fo = nn.Linear(D, 32), nn.ModuleList([Block(True) for _ in range(3)]), nn.Linear(D, 128)
            self.cb, self.ze = nn.Parameter(torch.randn(16, 32) * 0.1), nn.Linear(32, D)
            self.b, self.pq, self.po = nn.ModuleList([Block() for _ in range(6)]), nn.Parameter(torch.randn(1, 8, D) * 0.02), nn.Linear(D, 16)
            self.dec, self.dq = nn.ModuleList([Block(True) for _ in range(2)]), nn.Parameter(torch.randn(1, NA, D) * 0.02)
            self.do = nn.Linear(D, 7)
        if m in ("dreamvla", "univla"):
            import torchvision
            r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pre else None)
            self.res = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2).eval().requires_grad_(False)   # 128 x 8 x 8
        if m == "genie":
            self.l1, self.l2 = nn.Linear(32, D), nn.ModuleList([Block() for _ in range(3)])
            self.ld, self.cb, self.le = nn.Linear(D, 32), nn.Parameter(torch.randn(8, 32) * 0.1), nn.Linear(32, D)
            self.r = Video(16, 16, 3, False, 1)                                                                 # decoder of the latent action model
            self.te2 = nn.Embedding(513, D)
            self.net = Video(o=512, causal=True)
        if m == "worldvla":
            self.net, self.off = Token(512 + BIN + 2, 64 + NA * 7 + 2 + 64), 512
        if m == "cot_vla":
            self.net = Token(512 + BIN + 2, 64 + 1 + 64 + 1 + NA * 7)

    # ---------------------------------------------------------------- helpers
    def rf(self, x):
        """frozen ResNet-18 features [B 64 128], x in [-1, 1]"""
        self.res.eval()
        m, s = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        with torch.no_grad():
            return F.layer_norm(self.res(((x + 1) / 2 - m) / s).float().flatten(2).transpose(1, 2), (128,))

    def vid_loss(self, z0, z1, c, per=False):
        """flow matching on future latents z1 [B H N k], z0 [B P N k] given clean; c [B P+H D]"""
        B, P = len(z0), z0.shape[1]
        t = torch.sigmoid(torch.randn(B, H, device=z0.device)) if per else torch.sigmoid(torch.randn(B, 1, device=z0.device)).expand(-1, H)
        n, a = torch.randn_like(z1), t[:, :, None, None]
        x = torch.cat([z0, (1 - a) * n + a * z1], 1)
        o = self.net(x, c + self.te(temb(torch.cat([torch.ones(B, P, device=z0.device), t], 1))))
        return F.mse_loss(o[:, P:], z1 - n)

    def vid_sample(self, z0, c, steps=16, uncond=None, g=1.5):
        B, P = len(z0), z0.shape[1]
        x = torch.randn(B, H, *z0.shape[2:], device=z0.device)
        for i in range(steps):
            t = torch.cat([torch.ones(B, P, device=z0.device), torch.full((B, H), i / steps, device=z0.device)], 1)
            v = self.net(torch.cat([z0, x], 1), c + self.te(temb(t)))[:, P:]
            if uncond is not None:
                v = v + (g - 1) * (v - self.net(torch.cat([z0, x], 1), uncond + self.te(temb(t)))[:, P:])
            x = x + v / steps
        return x

    def act_c(self, b, P=1):
        """frame-level condition: task for the given frames, task + actions of the two steps before for the future ones"""
        a = self.ae_(b["a"].reshape(-1, H, 14))
        return self.task(b["t"])[:, None] + torch.cat([torch.zeros(len(a), P, D, device=a.device, dtype=a.dtype), a], 1)

    def enc(self, b, extra, blocks, mask=None):
        """task + image tokens of both cameras + extra query tokens"""
        h = torch.cat([self.i(torch.cat([b["z"][:, 0], b["zw"][:, 0]], 1)) + self.pi, extra], 1)
        c = self.task(b["t"])[:, None]
        for k in blocks:
            h = k(h, c, mask)
        return h[:, 128:]

    def lam(self, f0, f1, cb, zd, blocks, inp, q):
        """latent action from two sets of tokens -> quantised vectors, commitment loss, codes"""
        h = torch.cat([inp(torch.cat([f0, f1], -1)) if inp.in_features == 2 * f0.shape[-1] else torch.cat([inp(f0), inp(f1)], 1),
                       q.expand(len(f0), -1, -1)], 1)
        c = torch.zeros(len(h), 1, D, device=h.device, dtype=h.dtype)
        for b in blocks:
            h = b(h, c)
        z = zd(h[:, -q.shape[1]:]).float()
        k = torch.cdist(z, cb[None].float().expand(len(z), -1, -1)).argmin(-1)
        e = cb[k]
        return z + (e - z).detach(), F.mse_loss(z, e.detach()) * 0.25 + F.mse_loss(e, z.detach()), k

    # ---------------------------------------------------------------- one training step; b = batch (dict)
    def loss(self, b):
        m = self.m
        if m == "irasim":
            return self.vid_loss(b["z"][:, :1], b["z"][:, 1:], self.act_c(b))
        if m == "vid2world":
            c = self.act_c(b)
            drop = (torch.rand(*c.shape[:2], 1, device=c.device) < 0.15).to(c.dtype)
            return self.vid_loss(b["z"][:, :1], b["z"][:, 1:], c * (1 - drop) + self.drop * drop, per=True)
        if m == "ctrl_world":
            z = torch.cat([torch.cat([b["zp"], b["z"]], 1), torch.cat([b["zwp"], b["zw"]], 1)], 2)
            return self.vid_loss(z[:, :3], z[:, 3:], self.act_c(b, 3))
        if m in ("unipi", "vidman", "vpp", "mimicvideo"):
            c = self.task(b["t"])[:, None].expand(-1, H + 1, -1)
            if self.ph == 0:
                r = self.vid_loss(b["z"][:, :1], b["z"][:, 1:], c)
                if m == "unipi":
                    z = b["z"] + 0.1 * torch.randn_like(b["z"])
                    r = r + F.smooth_l1_loss(self.idm_a(z), b["a"])
                return r
            if m == "vidman":
                return F.l1_loss(self.act_vidman(b), b["a"])
            return self.head.loss(b["a"], self.vfeat(b))
        if m in ("cogact", "dreamvla"):
            q = self.queries(b)
            if m == "cogact":
                return self.head.loss(b["a"], q)
            mv = (b["z"][:, -1] - b["z"][:, 0]).abs().mean(-1)                                                    # moving region = largest latent change
            y = (mv > mv.quantile(0.8, dim=1, keepdim=True)).float()
            return self.head.loss(b["a"], q) + 0.2 * F.binary_cross_entropy_with_logits(self.dyn(q[:, :64])[..., 0].float(), y) + \
                0.2 * F.smooth_l1_loss(self.sem(q[:, 64:128]).float(), self.rf(b["x"][:, -1]))
        if m == "discrete_diffusion_vla":
            k = self.bins(b["a"])
            r = torch.cos(torch.rand(len(k), 1, device=k.device) * np.pi / 2)
            mk = torch.rand(k.shape, device=k.device) < r.clamp_min(0.03)
            mk[:, 0] |= ~mk.any(1)
            return F.cross_entropy(self.dd(b, torch.where(mk, BIN, k))[mk], k[mk])
        if m == "univla":
            f0, f1 = self.rf(b["x"][:, 0]), self.rf(b["x"][:, -1])
            if self.ph == 0:
                c = self.task(b["t"])[:, None]
                q = torch.cat([self.lq, self.lq[:, :0]], 1)
                e, cm, _ = self.lam(f0, f1, self.cb, self.zd, self.fe, self.fi, q)
                h = self.fi(f0) + self.tq
                for k in self.fd:                                                                                # the task is given, so the code keeps the action
                    h = k(h, c, None, self.ze(e.to(h.dtype)))
                return F.mse_loss(self.fo(h).float(), f1) + cm
            with torch.no_grad():
                e, _, k = self.lam(f0, f1, self.cb, self.zd, self.fe, self.fi, self.lq)
            h = self.enc(b, self.pq.expand(len(k), -1, -1), self.b)
            p = self.po(h).float()
            return F.cross_entropy(p.flatten(0, 1), k.flatten()) + 2 * F.l1_loss(self.dec_a(p, h), b["a"])
        if m == "genie":
            z = b["z"]
            e, cm, _ = self.genie_a(z)
            r = self.r(z[:, :-1].flatten(0, 1)[:, None], self.le(e.to(z.dtype)).flatten(0, 1)[:, None])[:, 0]
            k = b["k"][:, 1:]
            u = torch.rand(len(k), 1, 1, device=k.device) * 0.5 + 0.5
            mk = torch.rand(k.shape, device=k.device) < u
            mk[:, :, 0] = True
            o = self.genie_net(b["k"][:, :1], torch.where(mk, 512, k), e.detach())
            return F.cross_entropy(o[mk], k[mk]) + 4 * F.mse_loss(r, z[:, 1:].flatten(0, 1)) + cm
        k, a = b["k"], self.bins(b["a"]) + 512
        B, c, sep = len(k), self.task(b["t"]), torch.full((len(k), 1), 512 + BIN, device=k.device)
        if m == "worldvla":
            s = torch.cat([k[:, 0], sep, a, sep + 1, k[:, 4]], 1)
            o = self.net(s, c, self.w_mask(s.shape[1], k.device))
            return F.cross_entropy(o[:, 64:64 + NA * 7].flatten(0, 1), a.flatten()) + 0.2 * F.cross_entropy(o[:, 65 + NA * 7:-1].flatten(0, 1), k[:, 4].flatten())
        s = torch.cat([k[:, 0], sep, k[:, 4], sep + 1, a], 1)                                                     # cot_vla: goal image, then actions
        o = self.net(s[:, :-1], c, self.causal(s.shape[1] - 1, k.device))
        return 0.5 * F.cross_entropy(o[:, 64:128].flatten(0, 1), k[:, 4].flatten()) + F.cross_entropy(o[:, 129:].flatten(0, 1), a.flatten())

    # ---------------------------------------------------------------- parts
    def idm_a(self, z):
        """actions between neighbouring frames [B H+1 64 16] -> [B 16 7]"""
        p = torch.cat([z[:, :-1], z[:, 1:]], -1).flatten(0, 1).transpose(1, 2).reshape(-1, 32, 8, 8)
        return self.idm(p).float().view(len(z), NA, 7)

    def one_step(self, b, t, keep=True):
        """hidden states of the video model for pure (or strong) noise in place of the future"""
        B, dev = len(b["z"]), b["z"].device
        x = torch.cat([b["z"][:, :1], torch.randn(B, H, 64, 16, device=dev)], 1)
        c = self.task(b["t"])[:, None].expand(-1, H + 1, -1)
        tt = torch.cat([torch.ones(B, 1, device=dev), torch.full((B, H), t, device=dev)], 1)
        return self.net(x, c + self.te(temb(tt)), True)[1]

    def vfeat(self, b):
        with torch.no_grad():
            hs = self.one_step(b, 0.0)
        if self.m == "mimicvideo":
            return self.mp(torch.cat([hs[3][:, ::4].flatten(1, 2), b["zw_e"] if "zw_e" in b else hs[3][:, 0]], 1))
        h = torch.cat([hs[2][:, ::4].flatten(1, 2), hs[4][:, ::4].flatten(1, 2)], 1)
        q, c = self.q.expand(len(h), -1, -1), self.task(b["t"])[:, None]
        for k in self.vf:
            q = k(q, c, None, h)
        return q

    def act_vidman(self, b):
        """implicit inverse dynamics: action queries read every layer through gated adapters; the backbone learns slowly"""
        hs = self.one_step(b, 0.0)
        q = self.q.expand(len(b["z"]), -1, -1) + self.task(b["t"])[:, None]
        for h, a, n, g in zip(hs, self.ad, self.an, self.gate):
            m = h[:, ::4].flatten(1, 2)
            q = q + (1 + torch.tanh(g)) * a(n(q), m, m, need_weights=False)[0]
        return self.ao(q).float()

    def queries(self, b):
        if self.m == "cogact":
            return self.enc(b, self.q.expand(len(b["z"]), -1, -1), self.b)
        n = 128 + 136
        g = torch.cat([torch.zeros(128), torch.ones(64), torch.full((64,), 2), torch.full((8,), 3)]).to(self.q.device)
        mask = (g[:, None] != g[None]) & (g[None] > 0) & (g[:, None] != 3)                                         # knowledge queries apart; the 8 action queries see all
        assert mask.shape[0] == n
        return self.enc(b, self.q.expand(len(b["z"]), -1, -1), self.b, mask)

    def bins(self, a):
        return ((a.clamp(-2.5, 2.5) + 2.5) / 5 * BIN).long().clamp(0, BIN - 1).flatten(1)

    def unbin(self, p):
        """expected value of the most likely bin and its two neighbours; p [.. BIN]"""
        k = p.argmax(-1, keepdim=True)
        j = (k + torch.arange(-1, 2, device=p.device)).clamp(0, BIN - 1)
        w = p.gather(-1, j)
        return ((w * ((j + 0.5) / BIN * 5 - 2.5)).sum(-1) / w.sum(-1).clamp_min(1e-9))

    def dd(self, b, k):
        return self.o(self.enc(b, self.at(k) + self.ap, self.b)).float()

    def dec_a(self, p, h):
        """latent action tokens (straight-through) + visual context -> robot actions"""
        s = p.softmax(-1)
        o = F.one_hot(p.argmax(-1), 16).float() + s - s.detach()
        mem = torch.cat([self.ze((o @ self.cb.float()).to(h.dtype)), h], 1)
        q, c = self.dq.expand(len(p), -1, -1), torch.zeros(len(p), 1, D, device=p.device, dtype=h.dtype)
        for k in self.dec:
            q = k(q, c, None, mem)
        return self.do(q).float()

    def genie_a(self, z):
        p = self.l1(torch.cat([z[:, :-1], z[:, 1:]], -1)).flatten(0, 1)
        c = torch.zeros(len(p), 1, D, device=p.device, dtype=p.dtype)
        for b in self.l2:
            p = b(p, c)
        e = self.ld(p.mean(1)).float()
        k = torch.cdist(e, self.cb.float()).argmin(-1)
        q = self.cb[k]
        return (e + (q - e).detach()).view(len(z), H, 32), 0.25 * F.mse_loss(e, q.detach()) + F.mse_loss(q, e.detach()), k.view(len(z), H)

    def genie_net(self, k0, k, e):
        h = self.te2(torch.cat([k0, k], 1))
        return self.net(h, torch.cat([torch.zeros(len(k), 1, D, device=h.device, dtype=h.dtype), self.le(e.to(h.dtype))], 1), embedded=True)[:, 1:]

    @staticmethod
    def causal(n, dev):
        return torch.triu(torch.ones(n, n, dtype=torch.bool, device=dev), 1)

    def w_mask(self, n, dev):
        """causal, image tokens see each other, action tokens do not see earlier actions"""
        m = self.causal(n, dev)
        m[:64, :64] = False
        a = slice(65, 65 + NA * 7)
        m[a, a] = ~torch.eye(NA * 7, dtype=torch.bool, device=dev)
        return m

    # ---------------------------------------------------------------- prediction: latents [B H 64 16], tokens [B H 64] or actions [B 16 7]
    def predict(self, b):
        m = self.m
        if m == "irasim":
            return self.vid_sample(b["z"][:, :1], self.act_c(b))
        if m == "vid2world":                                                                                     # frame by frame
            c, zs, B = self.act_c(b), b["z"][:, :1], len(b["z"])
            u = self.drop.expand_as(c)
            for f in range(1, H + 1):
                x = torch.randn(B, 1, 64, 16, device=zs.device)
                for i in range(10):
                    t = self.te(temb(torch.cat([torch.ones(B, f, device=zs.device), torch.full((B, 1), i / 10, device=zs.device)], 1)))
                    y = torch.cat([zs, x], 1)
                    v, w = self.net(y, c[:, :f + 1] + t)[:, -1:], self.net(y, torch.cat([c[:, :f], u[:, :1]], 1) + t)[:, -1:]
                    x = x + (w + 1.3 * (v - w)) / 10
                zs = torch.cat([zs, x], 1)
            return zs[:, 1:]
        if m == "ctrl_world":
            z = torch.cat([torch.cat([b["zp"], b["z"][:, :1]], 1), torch.cat([b["zwp"], b["zw"][:, :1]], 1)], 2)
            return self.vid_sample(z, self.act_c(b, 3))[:, :, :64]
        if m == "genie":
            e, _, k = self.genie_a(b["z"])
            if b.get("random"):
                e = self.cb[torch.randint(8, k.shape, device=k.device)].float()
            K = b["k"][:, :1]
            for f in range(H):
                x = torch.full((len(K), 1, 64), 512, device=K.device)
                for i in range(6):
                    p = self.genie_net(K[:, :1], torch.cat([K[:, 1:], x], 1), e[:, :f + 1])[:, -1].softmax(-1)
                    c, t = p.max(-1)
                    fx = x[:, 0] < 512
                    t, c = torch.where(fx, x[:, 0], t), torch.where(fx, 9.0, c)
                    left = int(np.cos((i + 1) / 6 * np.pi / 2) * 64)
                    if left:
                        t = t.scatter(1, c.topk(left, 1, largest=False).indices, 512)
                    x = t[:, None]
                K = torch.cat([K, x], 1)
            return K[:, 1:]
        if m == "unipi":
            z = self.vid_sample(b["z"][:, :1], self.task(b["t"])[:, None].expand(-1, H + 1, -1))
            return self.idm_a(torch.cat([b["z"][:, :1], z], 1))
        if m == "vidman":
            return self.act_vidman(b)
        if m in ("vpp", "mimicvideo"):
            return self.head.sample(self.vfeat(b))
        if m == "dreamvla":
            return self.head.sample(self.queries(b))
        if m == "cogact":
            q = self.queries(b)
            s = torch.stack([self.head.sample(q) for _ in range(4)])                                              # weights = similarity to the first sample
            w = F.cosine_similarity(s.flatten(2), s[:1].flatten(2), dim=-1).mul(0.1).exp()
            return (s * (w / w.sum(0))[..., None, None]).sum(0)
        if m == "univla":
            h = self.enc(b, self.pq.expand(len(b["z"]), -1, -1), self.b)
            return self.dec_a(self.po(h).float(), h)
        if m == "discrete_diffusion_vla":
            B = len(b["z"])
            k = torch.full((B, NA * 7), BIN, device=b["z"].device)
            for i in range(8):
                p = self.dd(b, k).softmax(-1)
                c, t = p.max(-1)
                left = int(np.cos((i + 1) / 8 * np.pi / 2) * NA * 7)                                                # re-masking: every token can be reopened
                k = t.scatter(1, c.topk(left, 1, largest=False).indices, BIN) if left else t
            return self.unbin(p).view(B, NA, 7)
        k0, c = b["k"][:, 0], self.task(b["t"])
        sep = torch.full((len(k0), 1), 512 + BIN, device=k0.device)
        if m == "worldvla":                                                                                       # action tokens do not see each other: one pass is not
            s = torch.cat([k0, sep, torch.full((len(k0), NA * 7), 512, device=k0.device), sep + 1, k0], 1)          # enough only for the first, which reads the separator
            out = torch.zeros(len(k0), NA * 7, BIN, device=k0.device)
            for i in range(NA * 7):
                o = self.net(s[:, :65 + i], c, self.w_mask(s.shape[1], k0.device)[:65 + i, :65 + i])[:, -1, 512:512 + BIN]
                out[:, i] = o.softmax(-1)
                s[:, 65 + i] = o.argmax(-1) + 512
            return self.unbin(out).view(-1, NA, 7)
        s = torch.cat([k0, sep], 1)                                                                               # cot_vla
        for i in range(64):
            s = torch.cat([s, self.net(s, c, self.causal(s.shape[1], s.device))[:, -1, :512].argmax(-1, keepdim=True)], 1)
        s, out = torch.cat([s, sep + 1], 1), []
        for i in range(NA * 7):
            o = self.net(s, c, self.causal(s.shape[1], s.device))[:, -1, 512:512 + BIN]
            out.append(o.softmax(-1))
            s = torch.cat([s, o.argmax(-1, keepdim=True) + 512], 1)
        return self.unbin(torch.stack(out, 1)).view(-1, NA, 7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--nval", type=int, default=320)
    ap.add_argument("--max-min", type=float, default=240)
    ap.add_argument("--no-pre", action="store_true")
    a = ap.parse_args()
    run, m = make_run(f"rob4_{a.model}", "P4_ROBOT", "S-train", a.max_min), a.model

    def go():
        s = seed()
        rng, dev = np.random.default_rng(s), torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp, z = dev.type == "cuda", np.load(DATA / "p4_rob.npz")
        E, N = z["e"], len(z["e"])
        X, W = torch.from_numpy(z["x"]).to(dev), torch.from_numpy(z["w"]).to(dev)
        ck, ae = torch.load(DATA / "p4_rob_ae.pt", map_location=dev), ImgAE(16, m in VQ).to(dev).eval().requires_grad_(False)
        ae.load_state_dict(ck["vq" if m in VQ else "ae"])
        cont = ImgAE(16).to(dev).eval().requires_grad_(False)
        cont.load_state_dict(ck["ae"])
        img = lambda v: v.permute(0, 3, 1, 2).float() / 127.5 - 1                                              # noqa: E731
        with torch.no_grad():
            Z, ZW = (torch.cat([(cont.e(img(v)) / cont.std).flatten(2).transpose(1, 2) for v in q.split(512)]) for q in (X, W))
            K = torch.cat([ae.tok(img(v)) for v in X.split(512)]) if m in VQ else None
        A, T = torch.from_numpy(z["a"]).to(dev), torch.from_numpy(z["t"]).to(dev)
        ok = np.where((np.arange(N) + 2 * H < N) & (E == E[np.minimum(np.arange(N) + 2 * H, N - 1)]))[0]
        tr, va = ok[E[ok] % 10 != 0], ok[E[ok] % 10 == 0]
        first = np.searchsorted(E, E)                                                                            # first frame of the episode
        at = A[torch.from_numpy(E % 10 != 0).to(dev)]                                                            # all frames of the train episodes
        mu, sd = at.mean(0), at.std(0).clamp_min(1e-2)

        def get(i):
            t = torch.from_numpy(i).to(dev)
            f = t[:, None] + 2 * torch.arange(H + 1, device=dev)
            p = torch.from_numpy(np.stack([np.maximum(i - q, first[i]) for q in (16, 8)], 1)).to(dev)
            b = dict(z=Z[f], zw=ZW[f], zp=Z[p], zwp=ZW[p], t=T[t], a=(A[t[:, None] + torch.arange(NA, device=dev)] - mu) / sd)
            if m in VQ:
                b["k"] = K[f]
            if m in ("dreamvla", "univla"):
                b["x"] = img(X[f[:, [0, -1]]].flatten(0, 1)).view(len(i), 2, 3, 64, 64)
            if EXTRA is not None:
                b.update(EXTRA(i, X, Z, ZW, E))
            return b
        net = Net(m, int(T.max()) + 1, not a.no_pre).to(dev)
        two = m in TWO
        ema = None
        for ph in range(2 if two else 1):
            net.ph, n = ph, a.steps // (2 if two else 1)
            key = "loss_stage1" if two and ph == 0 else "loss"
            bb = {id(p) for p in net.net.parameters()} if two and hasattr(net, "net") and m != "univla" and ph == 1 else set()
            if m in ("vpp", "mimicvideo") and ph == 1:
                net.net.requires_grad_(False)
            P = [p for p in net.parameters() if p.requires_grad]
            opt = torch.optim.AdamW([{"params": [p for p in P if id(p) not in bb]}, {"params": [p for p in P if id(p) in bb]}], 3e-4, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, [3e-4, 3e-5], total_steps=n + 1, pct_start=0.05)
            ema = copy.deepcopy(net).eval().requires_grad_(False)
            for step in range(n):
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    loss = net.loss(get(rng.choice(tr, a.bs)))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(P, 1)
                opt.step()
                sch.step()
                with torch.no_grad():
                    k = 0.999 if step > 2000 else 0.95
                    for p, q in zip(ema.parameters(), net.parameters()):
                        p.mul_(k).add_(q, alpha=1 - k)
                if step % 25 == 0:
                    run.log(ph * n + step, **{key: loss.item()})
                if run.out_of_time():
                    break
        iv = va[np.linspace(0, len(va) - 1, min(a.nval, len(va))).astype(int)]
        val, ref, info, ceil, swap = [], [], [], [], []
        torch.manual_seed(777)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
            for i in range(0, len(iv), 32):
                j = iv[i:i + 32]
                b = get(j)
                if m in WM:
                    f = torch.from_numpy(j).to(dev)[:, None] + 2 * torch.arange(1, H + 1, device=dev)
                    y, x0 = img(X[f].flatten(0, 1)), img(X[torch.from_numpy(j).to(dev)]).repeat_interleave(H, 0)
                    dec = lambda o: ae.untok(o.flatten(0, 1)) if m == "genie" else cont.d(o.flatten(0, 1).transpose(1, 2).reshape(-1, 16, 8, 8).float() * cont.std).float()  # noqa: E731,E501
                    mse = lambda o: ((o.clamp(-1, 1) - y) / 2).pow(2).flatten(1).mean(1)                              # noqa: E731
                    val.append(mse(dec(ema.predict(b))))
                    info.append(mse(x0))
                    ref.append(mse(dec(ema.predict(dict(b, random=True)))) if m == "genie" else info[-1])
                    ceil.append(mse(dec(b["k"][:, 1:] if m == "genie" else b["z"][:, 1:])))
                    if i == 0:
                        np.savez_compressed(run.dir / "samples.npz", true=X[f[:4]].cpu().numpy(), pred=((dec(ema.predict(b))[:32].clamp(-1, 1) + 1) * 127.5).byte().cpu().numpy())
                else:
                    val.append((ema.predict(b).float() - b["a"]).abs().mean((1, 2)))
                    w = {k: (v.roll(len(j) // 2, 0) if k in ("z", "zw", "zp", "zwp", "k", "x", "zg") else v) for k, v in b.items()}      # images of other frames
                    swap.append((ema.predict(w).float() - b["a"]).abs().mean((1, 2)))
                    ref.append(b["a"].abs().mean((1, 2)))
        v, r = torch.cat(val).mean().item(), torch.cat(ref).mean().item()
        if m in WM:
            db = lambda q: -10 * float(np.log10(max(q, 1e-9)))                                                      # noqa: E731
            ex = f"present frame repeated {db(torch.cat(info).mean().item()):.2f} dB, tokenizer alone {db(torch.cat(ceil).mean().item()):.2f} dB"
            v, r = db(v), db(r)
        else:
            ex = f"open loop, normalised actions; with the images of other frames {torch.cat(swap).mean().item():.4f} (information)"
        conv = loss_decreased(run)
        ok_ = conv and (v > r if m in WM else v < r)
        rn = "random latent actions" if m == "genie" else "the present frame repeated" if m in WM else "the mean action"
        return finish(run, "pass" if ok_ else "fail", f"converged, better than {rn}" if ok_ else ("no loss decrease" if not conv else f"not better than {rn}"),
                      "val PSNR of 8 future frames (dB)" if m in WM else "val action error, 16 steps, normalised (lower is better)", round(v, 4), round(r, 4),
                      f"{NOTES[m]}; {ex}; {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters, {a.steps} steps, batch {a.bs}, {len(tr)} train "
                      f"windows, {len(iv)} val windows{gpu_note()}")
    guarded(run, NOTES[m], go)


if __name__ == "__main__":
    main()
