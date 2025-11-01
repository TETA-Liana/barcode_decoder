# decode_ean13.py
# Minimal EAN-13 decoder from an image using Pillow + NumPy only.

import sys
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
from PIL import Image

LEFT_A = {
    (3, 2, 1, 1): "0", (2, 2, 2, 1): "1", (2, 1, 2, 2): "2", (1, 4, 1, 1): "3",
    (1, 1, 3, 2): "4", (1, 2, 3, 1): "5", (1, 1, 1, 4): "6", (1, 3, 1, 2): "7",
    (1, 2, 1, 3): "8", (3, 1, 1, 2): "9",
}
LEFT_B = {
    (1, 1, 2, 3): "0", (1, 2, 2, 2): "1", (2, 2, 1, 2): "2", (1, 1, 4, 1): "3",
    (2, 3, 1, 1): "4", (1, 3, 2, 1): "5", (4, 1, 1, 1): "6", (2, 1, 3, 1): "7",
    (3, 1, 2, 1): "8", (2, 1, 1, 3): "9",
}
RIGHT_C = LEFT_A  # same patterns on right side but always C

FIRST_DIGIT_PARITY = {
    "AAAAAA": "0", "AABABB": "1", "AABBAB": "2", "AABBBA": "3",
    "ABAABB": "4", "ABBAAB": "5", "ABBBAA": "6", "ABABAB": "7",
    "ABABBA": "8", "ABBABA": "9",
}

def load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))

def otsu_threshold(arr: np.ndarray) -> int:
    hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    total = arr.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b = 0.0
    w_b = 0.0
    var_max = -1.0
    thr = 127
    for t in range(256):
        w_b += hist[t]
        if w_b == 0: 
            continue
        w_f = total - w_b
        if w_f == 0: 
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > var_max:
            var_max = var_between
            thr = t
    return thr

def find_roi(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    y0, y1 = int(h*0.35), int(h*0.65)
    band = gray[y0:y1]
    dif = np.abs(np.diff(band.astype(np.int16), axis=1))
    score = dif.mean(axis=0)
    ks = max(5, w // 200)
    smooth = np.convolve(score, np.ones(ks)/ks, mode="same")
    thr = smooth.mean() + 0.5 * smooth.std()
    mask = smooth > thr
    if not mask.any():
        return band
    idx = np.where(mask)[0]
    x0 = max(0, idx.min() - w // 50)
    x1 = min(w, idx.max() + w // 50 + 1)
    return gray[max(0, y0 - h // 10):min(h, y1 + h // 10), x0:x1]

def binarize_centerline(roi: np.ndarray) -> np.ndarray:
    h, w = roi.shape
    yc = h // 2
    band_h = max(3, h // 20)
    band = roi[max(0, yc-band_h):min(h, yc+band_h)]
    col = band.mean(axis=0)
    thr = otsu_threshold(col.astype(np.uint8))
    line = (col < thr).astype(np.uint8)  # black=1, white=0
    return line

def to_runs(bin_line: np.ndarray) -> List[int]:
    runs = []
    cur, cnt = bin_line[0], 1
    for v in bin_line[1:]:
        if v == cur:
            cnt += 1
        else:
            runs.append(cnt)
            cur, cnt = v, 1
    runs.append(cnt)
    return runs

def normalize_runs(runs: List[int]) -> List[int]:
    med = np.median(np.array(runs, dtype=float))
    med = 1.0 if med <= 0 else med
    return [int(round(r/med)) for r in runs]

def locate_guards(bin_line: np.ndarray) -> Optional[Tuple[int,int,int,int,int,int]]:
    runs = to_runs(bin_line)
    colors = []
    c = bin_line[0]
    for _ in runs:
        colors.append(c)
        c = 1 - c
    r = normalize_runs(runs)

    def match(i, pattern, patt_colors):
        return r[i:i+len(pattern)] == pattern and colors[i:i+len(pattern)] == patt_colors

    black, white = 1, 0
    s = next((i for i in range(len(r)-2) if match(i, [1,1,1], [black, white, black])), None)
    if s is None: return None
    m = next((i for i in range(s+3, len(r)-4) if match(i, [1,1,1,1,1], [white, black, white, black, white])), None)
    if m is None: return None
    e = next((i for i in range(m+5, len(r)-2) if match(i, [1,1,1], [black, white, black])), None)
    if e is None: return None
    return s, s+3, m, m+5, e, e+3  # run-index ranges

def groups_of_four(runs: List[int], start_run: int, n_digits: int) -> List[Tuple[int,int,int,int]]:
    out, i = [], start_run
    for _ in range(n_digits):
        if i+4 > len(runs): return []
        grp = tuple(runs[i:i+4])
        out.append(grp)
        i += 4
    return out

def widths4(group: Tuple[int,int,int,int]) -> Tuple[int,int,int,int]:
    total = sum(group)
    scale = [g * 4.0 / total for g in group]
    return tuple(int(round(v)) for v in scale)

def decode_left(group: Tuple[int,int,int,int]) -> Tuple[Optional[str], Optional[str]]:
    w = widths4(group)
    if w in LEFT_A: return LEFT_A[w], "A"
    if w in LEFT_B: return LEFT_B[w], "B"
    return None, None

def decode_right(group: Tuple[int,int,int,int]) -> Optional[str]:
    w = widths4(group)
    return RIGHT_C.get(w)

def decode_from_line(bin_line: np.ndarray) -> Optional[str]:
    guards = locate_guards(bin_line)
    if guards is None: return None
    s0, s1, m0, m1, e0, e1 = guards
    runs = to_runs(bin_line)

    left_groups = groups_of_four(runs, s1, 6)
    right_groups = groups_of_four(runs, m1, 6)
    if not left_groups or not right_groups: return None

    left_digits, parity = [], []
    for g in left_groups:
        d, p = decode_left(g)
        if d is None: return None
        left_digits.append(d); parity.append(p)

    right_digits = []
    for g in right_groups:
        d = decode_right(g)
        if d is None: return None
        right_digits.append(d)

    first = FIRST_DIGIT_PARITY.get("".join(parity))
    if first is None: return None

    code12 = first + "".join(left_digits) + "".join(right_digits[:-1])
    check = int(right_digits[-1])

    s = 0
    for i, ch in enumerate(code12, start=1):
        v = int(ch)
        s += v if i % 2 else v * 3
    calc = (10 - (s % 10)) % 10
    if calc != check: 
        return None
    return code12 + str(check)

def decode_image(path: Path) -> Optional[str]:
    g = load_gray(path)
    roi = find_roi(g)
    line = binarize_centerline(roi)
    # try normal and inverted
    return decode_from_line(line) or decode_from_line(1 - line)

def main(argv):
    img = Path(argv[1]) if len(argv) > 1 else Path("image.png")
    if not img.exists():
        print(f"Image not found: {img}")
        return 2
    code = decode_image(img)
    if code is None:
        print("Failed to decode EAN-13.")
        return 1
    print(code)
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))