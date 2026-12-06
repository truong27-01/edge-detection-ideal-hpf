"""
Bai tap lon: Phat hien bien bang bo loc thong cao Ideal trong mien Fourier
So sanh voi Sobel: do ro net cua bien va do nhay voi nhieu.

Chay:
    python edge_ideal_hpf.py                    # dung anh tong hop (co ground truth)
    python edge_ideal_hpf.py --image anh.png    # dung anh that
    python edge_ideal_hpf.py --d0 30 --out ketqua
Yeu cau: numpy, matplotlib (+ Pillow neu doc anh that). Khong can scipy.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZE = 256          # kich thuoc anh (luy thua cua 2 de dung FFT radix-2)
BORDER = 6          # bo vien de tranh bien gia do DFT tuan hoan


# ----------------------------------------------------------------------
# 1. BIEN DOI FOURIER 2D (tu cai dat, FFT radix-2 Cooley-Tukey)
# ----------------------------------------------------------------------
def fft1d(x):
    """FFT 1D doc theo truc cuoi cung; chieu dai phai la luy thua cua 2."""
    x = np.asarray(x, dtype=complex)
    n = x.shape[-1]
    if n == 1:
        return x
    even = fft1d(x[..., 0::2])
    odd = fft1d(x[..., 1::2])
    tw = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + tw, even - tw], axis=-1)


def fft2(img):
    """DFT 2D = FFT theo hang roi FFT theo cot."""
    a = fft1d(img)
    return fft1d(a.T).T


def ifft2(spec):
    """DFT nguoc: ifft2(X) = conj(fft2(conj(X))) / (M*N)."""
    m, n = spec.shape
    return np.conj(fft2(np.conj(spec))) / (m * n)


def fftshift(x):
    return np.roll(x, (x.shape[0] // 2, x.shape[1] // 2), axis=(0, 1))


# ----------------------------------------------------------------------
# 2. BO LOC THONG CAO IDEAL
# ----------------------------------------------------------------------
def ideal_highpass_mask(shape, d0):
    """H(u,v) = 0 neu D(u,v) <= D0, 1 neu D(u,v) > D0 (pho da dich ve tam)."""
    m, n = shape
    u = np.arange(m) - m // 2
    v = np.arange(n) - n // 2
    d = np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)
    return (d > d0).astype(float)


def ideal_hpf_response(img, d0):
    """Tra ve (do lon dap ung, pho, mat na)."""
    spec = fftshift(fft2(img))
    mask = ideal_highpass_mask(img.shape, d0)
    filtered = fftshift(spec * mask)            # fftshift tu nghich cho kich thuoc chan
    resp = np.abs(ifft2(filtered))
    return resp, spec, mask


# ----------------------------------------------------------------------
# 3. SOBEL, NGUONG HOA OTSU
# ----------------------------------------------------------------------
def sobel_response(img):
    p = np.pad(img, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return np.hypot(gx, gy)


def normalize(x):
    x = x - x.min()
    return x / (x.max() + 1e-12)


def otsu_threshold(resp, bins=256):
    r = normalize(resp)
    hist, edges = np.histogram(r, bins=bins, range=(0, 1))
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    mu_t = mu[-1]
    sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega) + 1e-12)
    return edges[np.argmax(sigma_b) + 1]


def to_edge_map(resp, thr=None):
    r = normalize(resp)
    r[:BORDER, :] = r[-BORDER:, :] = 0
    r[:, :BORDER] = r[:, -BORDER:] = 0
    if thr is None:
        thr = otsu_threshold(r)
    return r > thr


def ideal_hpf_edges(img, d0):
    resp, _, _ = ideal_hpf_response(img, d0)
    return to_edge_map(resp)


def sobel_edges(img):
    return to_edge_map(sobel_response(img))


# ----------------------------------------------------------------------
# 3b. HAM PHU TRO (thay scipy.ndimage, chi dung numpy)
# ----------------------------------------------------------------------
def gaussian_blur(img, sigma):
    """Lam mem Gauss tach roi (hang roi cot), bien phan chieu."""
    r = int(4 * sigma + 0.5)
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    h, w = img.shape
    p = np.pad(img, r, mode="symmetric")                              # (h+2r, w+2r)
    tmp = sum(k[i] * p[:, i:i + w] for i in range(2 * r + 1))         # loc theo hang -> (h+2r, w)
    return sum(k[i] * tmp[i:i + h, :] for i in range(2 * r + 1))      # loc theo cot  -> (h, w)


def binary_dilate(mask, tol):
    """Gian no anh nhi phan bang phan tu cau truc vuong (2*tol+1)."""
    m, n = mask.shape
    p = np.pad(mask, tol, mode="constant")
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(2 * tol + 1):
        for dx in range(2 * tol + 1):
            out |= p[dy:dy + m, dx:dx + n]
    return out


def binary_erode4(mask):
    """Xoi mon voi lang gieng 4 (chu thap)."""
    p = np.pad(mask, 1, mode="constant")
    return mask & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]


# ----------------------------------------------------------------------
# 4. ANH THU NGHIEM VA DO DO
# ----------------------------------------------------------------------
def synthetic_image(size=SIZE):
    """Anh co hinh chu nhat, hinh tron, tam giac + nen dang cap; tra ve (anh, bien ground truth)."""
    label = np.zeros((size, size), dtype=int)
    yy, xx = np.mgrid[:size, :size]
    label[40:110, 30:120] = 1                                        # chu nhat
    label[(yy - 170) ** 2 + (xx - 80) ** 2 < 45 ** 2] = 2            # hinh tron
    tri = (yy > 60) & (yy < 200) & (xx > 150) & (xx - 150 < (yy - 60) * 0.7) & (xx < 230)
    label[tri] = 3                                                   # tam giac
    levels = np.array([60.0, 200.0, 140.0, 235.0])
    img = levels[label]
    gt = np.zeros_like(label, dtype=bool)
    gt[:-1, :] |= label[:-1, :] != label[1:, :]
    gt[:, :-1] |= label[:, :-1] != label[:, 1:]
    img = gaussian_blur(img, 1.0)                            # lam mem nhe cho giong anh that
    return img, gt


def load_gray(path, size=SIZE):
    from PIL import Image
    im = Image.open(path).convert("L").resize((size, size))
    return np.asarray(im, dtype=float)


def evaluate(pred, gt, tol=2):
    """Precision / Recall / F1 voi dung sai tol pixel."""
    gt_d = binary_dilate(gt, tol)
    pr_d = binary_dilate(pred, tol)
    prec = (pred & gt_d).sum() / max(pred.sum(), 1)
    rec = (gt & pr_d).sum() / max(gt.sum(), 1)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return prec, rec, f1


def edge_thickness(edge):
    """Do day trung binh cua net bien: xoi mon dan, moi pixel duoc diem = so lan song sot."""
    if edge.sum() == 0:
        return 0.0
    depth = np.zeros(edge.shape)
    cur = edge.copy()
    while cur.any():
        depth += cur
        cur = binary_erode4(cur)
    return float(2 * depth[edge].mean())


# ----------------------------------------------------------------------
# 5. THI NGHIEM
# ----------------------------------------------------------------------
def run(args):
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    if args.image:
        img = load_gray(args.image)
        gt = None
    else:
        img, gt = synthetic_image()

    # kiem tra FFT tu cai dat so voi numpy
    err = np.max(np.abs(fft2(img) - np.fft.fft2(img)))
    print(f"[Kiem tra] sai so FFT tu cai dat vs numpy: {err:.3e}")

    # ---- Hinh 1: quy trinh va so sanh tren anh sach ----
    resp_h, spec, mask = ideal_hpf_response(img, args.d0)
    e_h = to_edge_map(resp_h)
    resp_s = sobel_response(img)
    e_s = to_edge_map(resp_s)

    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    ax = ax.ravel()
    ax[0].imshow(img, cmap="gray"); ax[0].set_title("Anh goc")
    ax[1].imshow(np.log1p(np.abs(spec)), cmap="gray"); ax[1].set_title("Pho bien do (log, da dich tam)")
    ax[2].imshow(mask, cmap="gray"); ax[2].set_title(f"Ideal HPF, D0 = {args.d0}")
    ax[3].imshow(normalize(resp_h), cmap="gray"); ax[3].set_title("Dap ung sau loc (|IDFT|)")
    ax[4].imshow(e_h, cmap="gray"); ax[4].set_title("Bien: Ideal HPF + Otsu")
    ax[5].imshow(normalize(resp_s), cmap="gray"); ax[5].set_title("Dap ung Sobel")
    ax[6].imshow(e_s, cmap="gray"); ax[6].set_title("Bien: Sobel + Otsu")
    if gt is not None:
        ax[7].imshow(gt, cmap="gray"); ax[7].set_title("Bien chuan (ground truth)")
    else:
        ax[7].axis("off")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "1_quy_trinh_va_so_sanh.png"), dpi=130)
    plt.close()

    print("\n=== ANH SACH (khong nhieu) ===")
    for name, e in [("Ideal HPF", e_h), ("Sobel", e_s)]:
        line = f"{name:10s} | so pixel bien = {int(e.sum()):6d} | do day ~ {edge_thickness(e):.2f}"
        if gt is not None:
            p, r, f = evaluate(e, gt)
            line += f" | P={p:.3f} R={r:.3f} F1={f:.3f}"
        print(line)

    # ---- Hinh 2: anh huong cua D0 ----
    d0s = [5, 15, 30, 60, 100]
    fig, ax = plt.subplots(1, len(d0s), figsize=(4 * len(d0s), 4.2))
    print("\n=== ANH HUONG CUA BAN KINH CAT D0 ===")
    for a, d0 in zip(ax, d0s):
        e = ideal_hpf_edges(img, d0)
        a.imshow(e, cmap="gray"); a.set_xticks([]); a.set_yticks([])
        t = f"D0 = {d0}"
        if gt is not None:
            p, r, f = evaluate(e, gt)
            t += f"\nF1 = {f:.3f}"
            print(f"D0 = {d0:3d} | P={p:.3f} R={r:.3f} F1={f:.3f} | pixel bien = {int(e.sum())}")
        a.set_title(t)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "2_anh_huong_D0.png"), dpi=130)
    plt.close()

    # ---- Hinh 3, 4: do nhay voi nhieu ----
    sigmas = [0, 5, 10, 20, 30]
    n_rep = 5
    rows = []
    fig, ax = plt.subplots(3, len(sigmas), figsize=(3.6 * len(sigmas), 11))
    print("\n=== DO NHAY VOI NHIEU GAUSS (trung binh %d lan) ===" % n_rep)
    hdr = "sigma | Ideal: F1  | Sobel: F1  | Ideal: #px | Sobel: #px" if gt is not None \
        else "sigma | Ideal: #px | Sobel: #px"
    print(hdr)
    base_h, base_s = int(e_h.sum()), int(e_s.sum())
    for j, s in enumerate(sigmas):
        f_h, f_s, n_h, n_s = [], [], [], []
        for k in range(n_rep):
            noisy = img + rng.normal(0, s, img.shape)
            eh, es = ideal_hpf_edges(noisy, args.d0), sobel_edges(noisy)
            n_h.append(eh.sum()); n_s.append(es.sum())
            if gt is not None:
                f_h.append(evaluate(eh, gt)[2]); f_s.append(evaluate(es, gt)[2])
            if k == 0:
                ax[0, j].imshow(np.clip(noisy, 0, 255), cmap="gray", vmin=0, vmax=255)
                ax[1, j].imshow(eh, cmap="gray"); ax[2, j].imshow(es, cmap="gray")
                ax[0, j].set_title(f"sigma = {s}")
        rows.append((s, np.mean(f_h) if f_h else np.nan, np.mean(f_s) if f_s else np.nan,
                     np.mean(n_h), np.mean(n_s)))
        r = rows[-1]
        if gt is not None:
            print(f"{s:5d} | {r[1]:10.3f} | {r[2]:10.3f} | {r[3]:10.0f} | {r[4]:10.0f}")
        else:
            print(f"{s:5d} | {r[3]:10.0f} | {r[4]:10.0f}")
    ax[0, 0].set_ylabel("Anh nhieu"); ax[1, 0].set_ylabel("Ideal HPF + Otsu"); ax[2, 0].set_ylabel("Sobel + Otsu")
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "3_nhieu_Gauss.png"), dpi=120)
    plt.close()

    rows = np.array(rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    if gt is not None:
        ax[0].plot(rows[:, 0], rows[:, 1], "o-", label="Ideal HPF")
        ax[0].plot(rows[:, 0], rows[:, 2], "s-", label="Sobel")
        ax[0].set_ylabel("F1 (dung sai 2 px)"); ax[0].set_title("Chat luong bien theo muc nhieu")
    else:
        ax[0].axis("off")
    ax[0].set_xlabel("do lech chuan nhieu sigma"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(rows[:, 0], rows[:, 3] / max(base_h, 1), "o-", label="Ideal HPF")
    ax[1].plot(rows[:, 0], rows[:, 4] / max(base_s, 1), "s-", label="Sobel")
    ax[1].set_xlabel("do lech chuan nhieu sigma"); ax[1].set_ylabel("so pixel bien / so pixel bien anh sach")
    ax[1].set_title("Muc tang bien gia"); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "4_do_thi_nhieu.png"), dpi=130)
    plt.close()
    print(f"\nDa luu hinh vao thu muc: {args.out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="duong dan anh that (khong bat buoc)")
    ap.add_argument("--d0", type=float, default=30, help="ban kinh cat cua Ideal HPF")
    ap.add_argument("--out", default="ketqua")
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args())
