"""VisionInspect: architecture + preprocessing + scoring. The notebook AND the backend import this same file."""
import base64, math
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN, STD = 0.5, 0.25
VERSION = "vi-1"
TYPE_REVIEW_THRESHOLD = 0.7


# ---------------------------------------------------------------- architecture
class Res(nn.Module):
    def __init__(s, i, o):
        super().__init__()
        s.b = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU(True),
                            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o))
        s.k = nn.Identity() if i == o else nn.Conv2d(i, o, 1, bias=False)

    def forward(s, x):
        return F.silu(s.b(x) + s.k(x))


class ResUNet(nn.Module):
    """Input: RGB + (x, y) coordinate channels. Output: 1-channel defect logit."""
    def __init__(s, bw=32):
        super().__init__()
        c = [bw, bw * 2, bw * 4, bw * 8, bw * 8]
        s.e = nn.ModuleList([Res(5 if i == 0 else c[i - 1], c[i]) for i in range(5)])
        s.d = nn.ModuleList([Res(c[4 - i] + c[3 - i], c[3 - i]) for i in range(4)])
        s.o = nn.Conv2d(c[0], 1, 1)
        for m in s.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.constant_(s.o.bias, -4.0)          # defects are rare pixels: start near "no defect"

    def forward(s, x, feats=False):
        sk = []
        for i, e in enumerate(s.e):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            sk.append(x)
        for i, d in enumerate(s.d):
            r = sk[3 - i]
            x = d(torch.cat([F.interpolate(x, size=r.shape[-2:], mode="bilinear", align_corners=False), r], 1))
        out = s.o(x)
        return (out, sk) if feats else out


# ---------------------------------------------------------------- DRAEM (trained from scratch, good images only)
class Draem(nn.Module):
    """Shared across products. Shallow repair net (local fixes only); segmenter sees only input - repair."""
    def __init__(s, bw=32):
        super().__init__()
        up = lambda i, o: nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), Res(i, o))
        s.rec = nn.Sequential(Res(3, bw), nn.MaxPool2d(2), Res(bw, bw * 2), nn.MaxPool2d(2), Res(bw * 2, bw * 4),
                              Res(bw * 4, bw * 4), up(bw * 4, bw * 2), up(bw * 2, bw), nn.Conv2d(bw, 3, 1), nn.Sigmoid())
        s.seg = ResUNet(bw)
        s.seg.e[0] = Res(6, bw)

    def forward(s, x01):
        r = s.rec(x01)
        d = (x01 - r) * 4
        return r, s.seg(torch.cat([d, d.abs()], 1))


# ---------------------------------------------------------------- preprocessing
def read_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def decode_rgb(data: bytes):
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("not a readable image")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def resize(rgb, size):
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def to_input(x01, coords):
    """x01: (B,3,S,S) float in [0,1] -> normalised 5-channel network input."""
    b, _, h, w = x01.shape
    if coords:
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=x01.device),
                                torch.linspace(-1, 1, w, device=x01.device), indexing="ij")
        c = torch.stack([xx, yy])[None].expand(b, -1, -1, -1)
    else:
        c = x01.new_zeros(b, 2, h, w)
    return torch.cat([(x01 - MEAN) / STD, c], 1)


def blur(x, sigma):
    k = int(sigma * 4) | 1
    t = torch.arange(k, device=x.device).float() - k // 2
    w = torch.exp(-t ** 2 / (2 * sigma * sigma))
    w = w / w.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="replicate"), w.view(1, 1, 1, k))
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="replicate"), w.view(1, 1, k, 1))


# ---------------------------------------------------------------- memory bank features
def patch_feats(skips):
    a = F.avg_pool2d(skips[2], 3, 1, 1)
    b = F.interpolate(F.avg_pool2d(skips[3], 3, 1, 1), size=a.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat([a, b], 1)


def embed(skips, mu, sd, proj, pos_w):
    """-> (B, h*w, D) patch vectors. pos_w > 0 adds patch position (fixed-pose products)."""
    r = patch_feats(skips)
    b, c, h, w = r.shape
    q = ((r - mu[None, :, None, None]) / sd[None, :, None, None]).permute(0, 2, 3, 1).reshape(b, h * w, c) @ proj
    if pos_w > 0:
        yy, xx = torch.meshgrid(torch.linspace(0, 1, h, device=r.device), torch.linspace(0, 1, w, device=r.device), indexing="ij")
        p = pos_w * torch.stack([yy, xx], -1).reshape(1, h * w, 2).expand(b, -1, -1)
        q = torch.cat([q, p], 2)
    return q, (h, w)


def bank_distance(q, bank):
    b2 = (bank ** 2).sum(1)
    out = []
    for j in range(0, len(q), 2048):
        a = q[j:j + 2048]
        out.append(((a ** 2).sum(1, keepdim=True) + b2[None] - 2 * a @ bank.T).amin(1))
    return torch.cat(out).clamp(min=0).sqrt()


def type_vector(skips, prob):
    """Feature vector for defect-type classification: pooled inside the predicted defect + whole image."""
    out = []
    for f in (skips[2], skips[3], skips[4]):
        m = F.interpolate(prob, size=f.shape[-2:], mode="bilinear", align_corners=False)
        out += [(f * m).sum((2, 3)) / m.sum((2, 3)).clamp(min=1e-6), f.mean((2, 3))]
    area = (prob > 0.5).float().mean((1, 2, 3))[:, None]
    return torch.cat(out + [area], 1)


# ---------------------------------------------------------------- inference (same code for calibration and backend)
class Inspector:
    def __init__(s, art, device=None):
        s.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        s.cfg = art["cfg"]
        s.net = ResUNet(s.cfg["bw"])
        s.net.load_state_dict(art["state_dict"])
        s.net.to(s.device).float().eval()
        s.pc = {k: v.to(s.device).float() for k, v in art["bank"].items()}
        s.cal = art.get("cal")
        s.clf = art.get("type_clf")
        s.draem = None
        if "draem" in art:
            s.draem = Draem(s.cfg["bw"])
            s.draem.load_state_dict(art["draem"])
            s.draem.to(s.device).float().eval()

    @classmethod
    def load(cls, path, device=None):
        return cls(torch.load(path, map_location="cpu", weights_only=True), device)

    @torch.no_grad()
    def raw_maps(s, batch_uint8):
        """batch (N,S,S,3) uint8 -> segmentation map, memory-bank map, both (N,S,S) float cpu."""
        cfg, S = s.cfg, s.cfg["img_size"]
        x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).permute(0, 3, 1, 2).float().to(s.device) / 255
        inp = to_input(x, cfg["coords"])
        lg, skips = s.net(inp, feats=True)
        p = torch.sigmoid(lg)
        if cfg["tta"]:
            for d in (2, 3):
                p = p + torch.sigmoid(s.net(to_input(x.flip(d), cfg["coords"]))).flip(d)
            p = p / 3
        if s.draem is not None:                     # DRAEM map replaces the plain U-Net map
            small = F.interpolate(x, size=(cfg["draem_size"],) * 2, mode="bilinear", align_corners=False)
            p = F.interpolate(torch.sigmoid(s.draem(small)[1]), size=(S, S), mode="bilinear", align_corners=False)
        seg = blur(p, 2 * S / 256)
        q, (h, w) = embed(skips, s.pc["mu"], s.pc["sd"], s.pc["proj"], cfg["pos_w"])
        dist = torch.stack([bank_distance(q[i], s.pc["bank"]).view(1, h, w) for i in range(len(q))])
        dist = blur(F.interpolate(dist, size=(S, S), mode="bilinear", align_corners=False), 4 * S / 256)
        return seg[:, 0].cpu(), dist[:, 0].cpu()

    @staticmethod
    def fuse(seg, dist, cal):
        a = ((seg - cal["seg_lo"]) / cal["seg_rng"]).clamp(min=0)
        b = ((dist - cal["pc_lo"]) / cal["pc_rng"]).clamp(min=0)
        return (1 - cal["w_bank"]) * a + cal["w_bank"] * b

    @staticmethod
    def image_score(maps, frac):
        flat = maps.flatten(1)
        return flat.topk(max(1, int(frac * flat.shape[1])), 1).values.mean(1)

    @staticmethod
    def clean_mask(m):
        amin = max(4, int(12 * (m.shape[-1] / 256) ** 2))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        out = np.zeros(m.shape, np.uint8)
        for j in range(1, n):
            if st[j, cv2.CC_STAT_AREA] >= amin:
                out[lab == j] = 1
        return out

    @torch.no_grad()
    def type_feats(s, x):
        """x: (B,3,S,S) in [0,1]. Backbone features pooled inside the predicted defect."""
        lg, skips = s.net(to_input(x, s.cfg["coords"]), feats=True)
        p = torch.sigmoid(lg)
        if s.draem is not None:
            small = F.interpolate(x, size=(s.cfg["draem_size"],) * 2, mode="bilinear", align_corners=False)
            p = F.interpolate(torch.sigmoid(s.draem(small)[1]), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return type_vector(skips, p).cpu()

    @torch.no_grad()
    def defect_type(s, rgb_resized):
        if not s.clf:
            return None, 0.0
        x = torch.from_numpy(rgb_resized.copy()).permute(2, 0, 1)[None].float().to(s.device) / 255
        v = s.type_feats(x)
        c = s.clf
        z = (v - c["mu"]) / c["sd"]
        pr = torch.softmax(z @ c["W"].T + c["b"], 1)[0]
        j = int(pr.argmax())
        return c["classes"][j], float(pr[j])

    def inspect(s, rgb):
        """rgb: original-size uint8 RGB image -> JSON-ready dict."""
        cfg, cal = s.cfg, s.cal
        small = resize(rgb, cfg["img_size"])
        seg, dist = s.raw_maps(small[None])
        m = s.fuse(seg, dist, cal)
        score = float(s.image_score(m, cal["topk"])[0])
        mask = s.clean_mask((m[0] > cal["pix_thr"]).numpy())
        has_localized_anomaly = bool(mask.any())
        image_anomaly = score > cal["img_thr"]
        bad = image_anomaly or has_localized_anomaly
        needs_review = cfg.get("status") == "HOLD"
        review_reasons = []
        if needs_review:
            review_reasons.append("This product model is on hold.")
        H, W = rgb.shape[:2]
        heat = np.clip(m[0].numpy() / (2 * cal["pix_thr"] + 1e-6), 0, 1)
        heat = cv2.applyColorMap((cv2.resize(heat, (W, H)) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        over = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.6, heat, 0.4, 0)
        big = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
        cont, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(over, cont, -1, (255, 255, 255), 2)
        mask_overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        highlighted = mask_overlay.copy()
        highlighted[big > 0] = (0, 0, 255)
        mask_overlay = cv2.addWeighted(mask_overlay, 0.6, highlighted, 0.4, 0)
        cv2.drawContours(mask_overlay, cont, -1, (0, 255, 255), 2)
        boxes = [dict(zip("xywh", map(int, cv2.boundingRect(c)))) for c in cont]
        out = dict(product=cfg["product"], is_defective=bool(bad), needs_review=needs_review,
                   review_reason=" ".join(review_reasons) or None,
                   decision_basis="image_score" if image_anomaly else "segmentation_mask" if has_localized_anomaly else "none",
                   score=round(score, 4), threshold=round(cal["img_thr"], 4),
                   defect_area_pct=round(float(mask.mean()) * 100, 3), regions=boxes,
                   base64_heatmap=base64.b64encode(cv2.imencode(".png", over)[1].tobytes()).decode(),
                   base64_segmentation=base64.b64encode(cv2.imencode(".png", mask_overlay)[1].tobytes()).decode(),
                   model_status=cfg.get("status", "UNKNOWN"))
        if bad or has_localized_anomaly:
            name, conf = s.defect_type(small)
            type_review_required = conf < TYPE_REVIEW_THRESHOLD
            out.update(
                defect_type=name or "unclassified",
                type_confidence=round(conf, 3),
                type_review_required=type_review_required,
            )
            if bad:
                out.update(
                    severity(
                        float(mask.mean()),
                        score,
                        cal["img_thr"],
                        name if not type_review_required else None,
                    )
                )
            elif needs_review:
                out["action"] = "MANUAL REVIEW"
        else:
            out["action"] = "PASS"
            out["type_review_required"] = False
        if cfg.get("status") == "HOLD":
            out["action"] = "MANUAL REVIEW"          # weak model never auto-passes or auto-rejects
        return out


TYPE_SCORE = {"crack": 95, "broken": 95, "missing": 95, "misplaced": 95, "swap": 95, "flip": 95, "cut": 80, "hole": 80,
              "poke": 80, "bent": 70, "squeez": 70, "fold": 70, "thread": 55, "contamination": 55, "glue": 55, "oil": 55,
              "liquid": 55, "color": 35, "print": 35, "scratch": 30}


def severity(area_frac, score, thr, type_name=None):
    """Project formula: size 30 % + location 25 % + type 25 % + confidence 20 %. Location is fixed at 90 (no zone map)."""
    size = min(100.0, 100.0 * (area_frac / 0.05) ** 0.5)
    tscore = next((v for k, v in TYPE_SCORE.items() if type_name and k in type_name), 50)
    conf = float(np.clip(50 + 50 * (score - thr) / max(abs(thr), 1e-6), 0, 100))
    sev = 0.30 * size + 0.25 * 90 + 0.25 * tscore + 0.20 * conf
    level = "Critical" if sev >= 80 else "High" if sev >= 60 else "Medium" if sev >= 40 else "Low"
    action = {"Critical": "REJECT", "High": "REWORK", "Medium": "MANUAL REVIEW", "Low": "MANUAL REVIEW"}[level]
    return dict(severity=round(sev, 1), level=level, action=action)

# ---- multi-layer memory bank. Models without cfg["layers"] behave exactly as before.
def layer_feats(skips, layers):
    size = skips[2].shape[-2:]                       # 1/4 resolution grid
    return torch.cat([F.interpolate(F.avg_pool2d(skips[i], 3, 1, 1), size=size,
                      mode="area" if i < 2 else "bilinear", **({} if i < 2 else {"align_corners": False})) for i in layers], 1)

def embed_layers(skips, layers, mu, sd, proj, pos_w):
    r = layer_feats(skips, layers)
    b, c, h, w = r.shape
    q = ((r - mu[None, :, None, None]) / sd[None, :, None, None]).permute(0, 2, 3, 1).reshape(b, h * w, c) @ proj
    if pos_w > 0:
        yy, xx = torch.meshgrid(torch.linspace(0, 1, h, device=r.device), torch.linspace(0, 1, w, device=r.device), indexing="ij")
        q = torch.cat([q, pos_w * torch.stack([yy, xx], -1).reshape(1, h * w, 2).expand(b, -1, -1)], 2)
    return q, (h, w)

def knn_distance(q, bank, k):
    b2 = (bank ** 2).sum(1)
    out = []
    for j in range(0, len(q), 2048):
        a = q[j:j + 2048]
        d2 = (a ** 2).sum(1, keepdim=True) + b2[None] - 2 * a @ bank.T
        out.append(d2.topk(k, 1, largest=False).values.clamp(min=0).sqrt().mean(1))
    return torch.cat(out)

_old_raw_maps = Inspector.raw_maps

@torch.no_grad()
def _raw_maps(s, batch_uint8):
    cfg = s.cfg
    if "layers" not in cfg:
        return _old_raw_maps(s, batch_uint8)
    S = cfg["img_size"]
    x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).permute(0, 3, 1, 2).float().to(s.device) / 255
    _, skips = s.net(to_input(x, cfg["coords"]), feats=True)
    q, (h, w) = embed_layers(skips, cfg["layers"], s.pc["mu"], s.pc["sd"], s.pc["proj"], cfg["pos_w"])
    d = torch.stack([knn_distance(q[i], s.pc["bank"], cfg["k"]).view(1, h, w) for i in range(len(q))])
    d = blur(F.interpolate(d, size=(S, S), mode="bilinear", align_corners=False), 4 * S / 256)
    return torch.zeros_like(d[:, 0]).cpu(), d[:, 0].cpu()

Inspector.raw_maps = _raw_maps

# ---- defect type names from reference examples (nearest class prototype, no network training)
@torch.no_grad()
def _region_vector(s, small):
    seg, dist = s.raw_maps(small[None])
    m = s.fuse(seg, dist, s.cal)[0]
    mask = m > s.cal["pix_thr"]
    if int(mask.sum()) < 16:
        mask = m >= torch.quantile(m.flatten(), .995)
    mask = mask[None, None].float().to(s.device)
    x = torch.from_numpy(small.copy()).permute(2, 0, 1)[None].float().to(s.device) / 255
    _, sk = s.net(to_input(x, s.cfg["coords"]), feats=True)
    out = []
    for f in (sk[2], sk[3], sk[4]):
        w = F.interpolate(mask, size=f.shape[-2:], mode="area")
        v = (f * w).sum((2, 3)) / w.sum((2, 3)).clamp(min=1e-6) - f.mean((2, 3))
        out.append(F.normalize(v, dim=1))
    inside = (x * mask).sum((2, 3)) / mask.sum((2, 3)).clamp(min=1)
    out += [3 * (inside - x.mean((2, 3))), mask.mean((1, 2, 3))[:, None].sqrt()]
    return F.normalize(torch.cat(out, 1), dim=1)[0].cpu()

_old_defect_type = Inspector.defect_type

def _defect_type(s, small):
    c = s.clf
    if not c or "protos" not in c:
        return _old_defect_type(s, small)
    if len(c["classes"]) == 1:
        return c["classes"][0], 1.0
    pr = torch.softmax(20 * (c["protos"] @ _region_vector(s, small)), 0)
    j = int(pr.argmax())
    return c["classes"][j], float(pr[j])

Inspector.region_vector = _region_vector
Inspector.defect_type = _defect_type
