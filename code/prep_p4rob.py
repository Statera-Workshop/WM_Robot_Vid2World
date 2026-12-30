"""prep_p4rob.py - LIBERO-Spatial demonstrations -> data/p4_rob.npz + image tokenizers data/p4_rob_ae.pt (robot video / action jobs).

    python p4/prep_p4rob.py [--steps 12000]
Source: openvla/modified_libero_rlds (all libero_spatial shards, read without TensorFlow). Kept: both cameras at 64 x 64, 7-d actions, task number,
episode number. Every 10th episode is the val split. Tokenizers (trained here on the train episodes, shared by all models of rob4.py): a continuous
autoencoder (8 x 8 x 16) and a VQ-VAE (8 x 8 tokens, 512 codes).
"""
import argparse
import io

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p4common import DATA, gpu_note, guarded, make_run
from vla_replay import episodes


def c2(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.SiLU())


class ImgAE(nn.Module):
    """[B 3 64 64] in [-1, 1] <-> [B c 8 8]"""
    def __init__(self, c=16, vq=False):
        super().__init__()
        self.e = nn.Sequential(c2(3, 64), c2(64, 128, 2), c2(128, 128), c2(128, 192, 2), c2(192, 192), c2(192, 256, 2), c2(256, 256), nn.Conv2d(256, c, 1))
        self.d = nn.Sequential(c2(c, 256), c2(256, 256), nn.Upsample(scale_factor=2), c2(256, 192), c2(192, 192), nn.Upsample(scale_factor=2), c2(192, 128),
                               c2(128, 128), nn.Upsample(scale_factor=2), c2(128, 64), nn.Conv2d(64, 3, 3, 1, 1))
        self.vq = vq
        self.register_buffer("cb", torch.randn(512, c))
        self.register_buffer("n", torch.ones(512))
        self.register_buffer("s", self.cb.clone())
        self.register_buffer("std", torch.ones(()))

    @torch.autocast("cuda", enabled=False)
    def quant(self, z):
        z = z.float()
        q = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
        k = torch.cdist(q, self.cb).argmin(1)
        if self.training:
            with torch.no_grad():
                o = F.one_hot(k, 512).float()
                self.n.mul_(0.99).add_(o.sum(0), alpha=0.01)
                self.s.mul_(0.99).add_(o.T @ q, alpha=0.01)
                self.cb.copy_(self.s / self.n.clamp_min(1e-3)[:, None])
                dead = self.n < 0.05
                if dead.any():
                    r = q[torch.randint(len(q), (int(dead.sum()),), device=q.device)].detach()
                    self.cb[dead], self.s[dead], self.n[dead] = r, r, 1.0
        e = self.cb[k].view(z.shape[0], z.shape[2], z.shape[3], -1).permute(0, 3, 1, 2)
        return z + (e - z).detach(), F.mse_loss(z, e.detach()), k.view(len(z), -1)

    def tok(self, x):
        return self.quant(self.e(x))[2]

    def untok(self, k):
        return self.d(self.cb[k].view(len(k), 8, 8, -1).permute(0, 3, 1, 2)).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--shards", type=int, default=99)
    a = ap.parse_args()
    run = make_run("prep_p4rob", "PREP", "prep", 180)

    def go():
        from huggingface_hub import HfApi, hf_hub_download
        from PIL import Image
        repo = "openvla/modified_libero_rlds"
        X, W, A, T, E, names, ne = [], [], [], [], [], [], 0
        px = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((64, 64), Image.BILINEAR))              # noqa: E731
        for f in sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if "libero_spatial" in f and "tfrecord-" in f)[:a.shards]:
            for e in episodes(hf_hub_download(repo, f, repo_type="dataset"), 10 ** 6):
                im, act = e["steps/observation/image"], e["steps/action"].reshape(-1, 7)
                if len(im) < 40:
                    continue
                t = e["steps/language_instruction"][0].decode()
                if t not in names:
                    names.append(t)
                wr = e.get("steps/observation/wrist_image", im)
                X += [px(b) for b in im]
                W += [px(b) for b in wr]
                A.append(act)
                T += [names.index(t)] * len(im)
                E += [ne] * len(im)
                ne += 1
        d = dict(x=np.stack(X), w=np.stack(W), a=np.concatenate(A).astype(np.float32), t=np.array(T), e=np.array(E), names=np.array(names))
        if not len(d["x"]) == len(d["a"]) == len(d["w"]):
            raise RuntimeError("different numbers of images and actions")
        np.savez(DATA / "p4_rob.npz", **d)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp = dev.type == "cuda"
        I = torch.from_numpy(np.stack([d["x"], d["w"]], 1))
        tr, va = np.where(d["e"] % 10 != 0)[0], np.where(d["e"] % 10 == 0)[0]
        rng, out, psnr = np.random.default_rng(777), {}, {}
        get = lambda i: I[torch.from_numpy(i), torch.from_numpy(rng.integers(2, size=len(i)))].to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1    # noqa: E731
        for name, vq in (("ae", False), ("vq", True)):
            torch.manual_seed(777)
            net = ImgAE(16, vq).to(dev)
            opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=a.steps + 1, pct_start=0.05)
            for step in range(a.steps):
                x = get(rng.choice(tr, 64))
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    z = net.e(x)
                    q, c = net.quant(z)[:2] if vq else (z + 0.02 * torch.randn_like(z), 1e-4 * (z ** 2).mean())
                    r = net.d(q).float()
                    loss = (r - x).abs().mean() + 2 * F.mse_loss(r, x) + 0.25 * c
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1)
                opt.step()
                sch.step()
                if step % 50 == 0:
                    run.log(step + (a.steps if vq else 0), **{"loss_" + name: loss.item()})
            net.eval()
            with torch.no_grad():
                x = get(rng.choice(va, 256))
                z = net.e(x)
                net.std.fill_(z.std().item())
                r = net.d(net.quant(z)[0] if vq else z).float()
                psnr[name] = -10 * float(((r - x) / 2).pow(2).mean().log10())
            out[name] = net.state_dict()
        torch.save(out, DATA / "p4_rob_ae.pt")
        ok = psnr["ae"] > 22 and psnr["vq"] > 18
        return run.finish("pass" if ok or a.steps < 1000 else "fail", "written" if ok else f"tokenizer too weak: {psnr}", "frames", len(d["x"]),
                          notes=f"{ne} episodes, {len(names)} tasks, wrist camera {'yes' if not np.array_equal(d['x'][:50], d['w'][:50]) else 'NO'}; val PSNR of "
                          f"the tokenizers {psnr}{gpu_note()}")
    guarded(run, "robot data", go)


if __name__ == "__main__":
    main()
