"""vla_replay.py - vision-language-action models, open-loop replay of recorded LIBERO demonstrations (S-infer, no simulator).

    python p4/vla_replay.py --model pi05        # openvla pi0 pi05 fastwam vla_jepa
Eight recorded episodes, 25 evenly spaced frames each. At every frame the model gets the recorded images, state and
instruction; its first predicted action is compared with the recorded one.
Metric: mean absolute error over the action dimensions, each divided by the standard deviation of the data set (lower is
better). Reference: always predicting the mean action. Pass: repeated output equal (same noise seed) and error below it.
The checkpoints were trained on LIBERO, so this checks loading, preprocessing and action decoding, not generalisation and
not task success.
openvla: authors' weights and authors' data (openvla/modified_libero_rlds, first shard, read without TensorFlow), Transformers.
others:  LeRobot library (Hugging Face) ports of the weights and lerobot/libero.
"""
import argparse
import io
import struct

import numpy as np
import torch

from p4common import clean_hf, finish, gpu_note, guarded, make_run, need_access

MODELS = {
    "openvla": ("openvla/openvla-7b-finetuned-libero-spatial", "OpenVLA 7B (Kim et al. 2024), LIBERO-Spatial fine-tune"),
    "lingbot_va": ("lerobot/lingbot_va_libero_long", "LingBot-VA (Causal World Modeling for Robot Control, 2026), autoregressive video-action model, LIBERO-Long "
                   "checkpoint, LeRobot port, text encoder on the CPU"),
    "pi0": ("lerobot/pi0_libero_finetuned", "pi0 (Black et al. 2024), LIBERO fine-tune, LeRobot port"),
    "pi05": ("lerobot/pi05_libero_finetuned", "pi0.5 (Physical Intelligence 2025), LIBERO fine-tune, LeRobot port"),
    "fastwam": ("lerobot/fastwam_libero_uncond_2cam224", "Fast-WAM, LIBERO checkpoint, LeRobot port, text encoder on the CPU"),
    "vla_jepa": ("lerobot/VLA-JEPA-LIBERO", "VLA-JEPA, LIBERO checkpoint, LeRobot port"),
}
EP, FR = 8, 25


# ---------------------------------------------------------------- RLDS episodes without TensorFlow
def varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 127) << s
        if c < 128:
            return r, i
        s += 7


def fields(b):
    """(field number, value) pairs of a protocol buffer message; length-delimited values as memoryview"""
    i = 0
    while i < len(b):
        t, i = varint(b, i)
        w = t & 7
        if w == 2:
            n, i = varint(b, i)
            yield t >> 3, b[i:i + n]
            i += n
        elif w == 0:
            v, i = varint(b, i)
            yield t >> 3, v
        elif w == 5:
            yield t >> 3, b[i:i + 4]
            i += 4
        elif w == 1:
            yield t >> 3, b[i:i + 8]
            i += 8
        else:
            raise ValueError("unknown wire type")


def example(b):
    """tf.train.Example -> {feature name: list of bytes | float array}"""
    out = {}
    for _, feats in fields(b):
        for _, entry in fields(feats):
            kv = dict(fields(entry))
            for kind, lst in fields(kv[2]):
                if kind == 1:
                    out[bytes(kv[1]).decode()] = [bytes(v) for _, v in fields(lst)]
                elif kind == 2:
                    out[bytes(kv[1]).decode()] = np.concatenate([np.frombuffer(v, "<f4") for _, v in fields(lst)] or [np.zeros(0)])
    return out


def episodes(path, n):
    with open(path, "rb") as f:
        for _ in range(n):
            h = f.read(12)
            if len(h) < 12:
                return
            data = f.read(struct.unpack("<Q", h[:8])[0])
            f.read(4)
            yield example(memoryview(data))


def openvla(mid):
    """returns predict(sample) -> action, samples [(input, recorded action)], mean, std"""
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    from transformers import AutoModelForVision2Seq, AutoProcessor
    repo = "openvla/modified_libero_rlds"
    shard = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if "libero_spatial" in f and "tfrecord-" in f)[0]
    proc = AutoProcessor.from_pretrained(mid, trust_remote_code=True)
    net = AutoModelForVision2Seq.from_pretrained(mid, trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda").eval()
    key = next(k for k in net.norm_stats if "libero_spatial" in k)
    st = net.norm_stats[key]["action"]
    S = []
    for e in episodes(hf_hub_download(repo, shard, repo_type="dataset"), EP):
        im, act, txt = e["steps/observation/image"], e["steps/action"].reshape(-1, 7).copy(), e["steps/language_instruction"]
        act[:, 6] = 1 - np.clip(act[:, 6], 0, 1)                                        # the authors' gripper convention (1 = open)
        S += [((im[t], txt[t].decode()), act[t]) for t in np.linspace(0, len(act) - 1, FR).astype(int)]

    def predict(x):
        im = Image.open(io.BytesIO(x[0])).convert("RGB")
        w, h = im.size
        c = 0.9 ** 0.5                                                                    # centre crop of 90 % of the area
        im = im.crop((w * (1 - c) / 2, h * (1 - c) / 2, w * (1 + c) / 2, h * (1 + c) / 2)).resize((224, 224), Image.LANCZOS)
        inp = proc(f"In: What action should the robot take to {x[1].lower()}?\nOut:", im).to("cuda", dtype=torch.bfloat16)
        return np.asarray(net.predict_action(**inp, unnorm_key=key, do_sample=False), float)
    return predict, S, np.array(st["mean"]), np.array(st["std"])


def lerobot(mid, name):
    from lerobot.configs import PreTrainedConfig
    from lerobot.datasets import LeRobotDataset
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.factory import get_policy_class
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = PreTrainedConfig.from_pretrained(mid)
    cfg.device = dev
    if hasattr(cfg, "dtype"):
        cfg.dtype = torch.bfloat16
    if hasattr(cfg, "text_encoder_device"):
        cfg.text_encoder_device = "cpu"
    if hasattr(cfg, "compile_model"):
        cfg.compile_model = False
    net = get_policy_class(cfg.type).from_pretrained(mid, config=cfg).to(dev).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=mid, preprocessor_overrides={"device_processor": {"device": dev}})
    ds = LeRobotDataset(name, episodes=list(range(EP)), video_backend="pyav")
    want = [k for k in cfg.input_features if k.startswith("observation.images") and "empty" not in k]
    have = [k for k in ds.meta.camera_keys]
    ren = {} if set(want) <= set(have) else dict(zip(sorted(have), sorted(want)))
    ep = np.array([int(v) for v in ds.hf_dataset["episode_index"]])
    S = []
    for e in np.unique(ep):
        i = np.where(ep == e)[0]
        for t in i[np.linspace(0, len(i) - 1, FR).astype(int)]:
            x = ds[int(t)]
            o = {ren.get(k, k): v for k, v in x.items() if k in have or k == "observation.state"}
            S.append(((o, x["task"]), x["action"].numpy().astype(float)))

    def predict(x):
        torch.manual_seed(777)
        net.reset()
        b = {k: v[None].to(dev) for k, v in x[0].items()}
        b["task"] = [x[1]]
        with torch.no_grad():
            a = post(net.select_action(pre(b)))
        return a.float().cpu().numpy().reshape(-1).astype(float)
    st = ds.meta.stats["action"]
    predict.note = f"cameras renamed {ren}" if ren else "camera names match"
    return predict, S, np.asarray(st["mean"], float).reshape(-1), np.asarray(st["std"], float).reshape(-1)


def lingbot(a):
    """LingBot-VA from the first frame of every episode, with its own history mechanism: the recorded images and actions of the past go back into the model
    after each chunk; every predicted action counts (up to 16 steps ahead)"""
    from lingbot_check import replay, setup
    run, (mid, note) = make_run("vla4_lingbot_va2", "P4_VLA", "S-infer", a.max_min), MODELS["lingbot_va"]

    def go():
        try:
            cfg, net, pre, post, ds = setup(range(EP))
            net.config.image_hflip = True                                                # the authors flip the raw picture top-bottom only, the data set also left-right
            item = lambda t: ds[int(t)]                                                  # noqa: E731
            lo, hi = (post(torch.full((1, len(cfg.used_action_channel_ids)), s)).float().cpu().numpy().reshape(-1) for s in (-1.0, 1.0))
            st = ds.meta.stats["action"]
            mean, std = np.asarray(st["mean"], float).reshape(-1), np.maximum(np.asarray(st["std"], float).reshape(-1), 1e-3)
            ep, E, B = np.array([int(v) for v in ds.hf_dataset["episode_index"]]), [], []
            two = [replay(net, pre, post, item, np.where(ep == 0)[0][:3], lo, hi, True)[0] for _ in range(2)]
            same = np.allclose(two[0], two[1], atol=1e-4)
            for e in np.unique(ep):
                p, r = replay(net, pre, post, item, np.where(ep == e)[0], lo, hi, True)
                E.append(np.abs(p - r) / std)
                B.append(np.abs(mean - r) / std)
                run.log(int(e), error=float(np.concatenate(E).mean()), reference=float(np.concatenate(B).mean()))
                if run.out_of_time():
                    break
        finally:
            clean_hf(mid)
        n, E, B = len(E), np.concatenate(E), np.concatenate(B)
        v, b = float(E.mean()), float(B.mean())
        ok = same and v < b
        return finish(run, "pass" if ok else "fail", "stable, below the mean-action error" if ok else ("repeated output differs" if not same else "not below the mean-action error"),
                      "normalised action error (lower is better)", round(v, 4), round(b, 4),
                      f"{note}; weights {mid}; {len(E)} frames of {n} whole LIBERO episodes, open loop with recorded images and actions as history; error per dimension "
                      f"{E.mean(0).round(2).tolist()}. Second test: the first one (0.6117, reference 0.6566) reset the model at every frame, gave it one image and left the "
                      f"pictures mirrored, which does not fit this autoregressive model{gpu_note()}")
    guarded(run, note, go)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["openvla", "pi0", "pi05", "fastwam", "vla_jepa", "lingbot_va"])
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    if a.model == "lingbot_va":
        return lingbot(a)
    run = make_run(f"vla4_{a.model}", "P4_VLA", "S-infer", a.max_min)
    mid, note = MODELS[a.model]

    def go():
        need_access(mid)
        if a.model in ("pi0", "pi05"):
            need_access("google/paligemma-3b-pt-224")                                      # tokenizer
        predict, S, mean, std = openvla(mid) if a.model == "openvla" else lerobot(mid, "lerobot/libero")
        std = np.maximum(std, 1e-3)
        same = all(np.allclose(predict(x), predict(x), atol=1e-4) for x, _ in S[:3])
        E, B = [], []
        for k, (x, y) in enumerate(S):
            p = predict(x)[: len(y)]
            E.append(np.abs(p - y) / std)
            B.append(np.abs(mean - y) / std)
            if k % 20 == 0:
                run.log(k, error=float(np.mean(E)), reference=float(np.mean(B)))
            if run.out_of_time():
                break
        e, b = float(np.mean(E)), float(np.mean(B))
        ok = same and e < b
        return finish(run, "pass" if ok else "fail", "stable, below the mean-action error" if ok else
                      ("repeated output differs" if not same else "not below the mean-action error"),
                      "normalised action error (lower is better)", round(e, 4), round(b, 4),
                      f"{note}; weights {mid}; {len(E)} frames of {EP} LIBERO episodes, open loop; error per dimension "
                      f"{np.mean(E, 0).round(2).tolist()}; {getattr(predict, 'note', 'authors data')}{gpu_note()}")
    try:
        guarded(run, note, go)
    finally:
        clean_hf(mid)


if __name__ == "__main__":
    main()
