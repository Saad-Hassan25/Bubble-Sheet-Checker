"""Synthetic phone photos of the project's own sheets, with known answers."""
import cv2
import numpy as np

W, H = 1725, 2156                                   # working size of the clean sheets
COL_X, ROW_Y = [530, 862, 1194, 1526], [424 + 170 * i for i in range(10)]
RX, RY = 54, 55                                     # inside of the printed ring
STYLES = {"BST0": "BST0.png", "BST1": "BST1.png", "BST2": "BST2.png"}
CONDITIONS = ("clean", "tilt", "shadow", "pencil", "sloppy", "blur_noise", "hard", "rot90", "rot180")


def blank_template(folder, style):
    """Load a sheet and replace each filled bubble with an empty one from the same column."""
    img = cv2.imread(f"{folder}/{STYLES[style]}", cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    for x in COL_X:
        cells = [img[y - 70:y + 71, x - 70:x + 71] for y in ROW_Y]
        empty = max(cells, key=lambda c: c.mean()).copy()
        for c in cells:
            c[:] = empty
    return img


def draw_mark(img, x, y, kind, rng):
    ink = int(rng.integers(5, 60)) if kind != "pencil" else int(rng.integers(90, 150))
    x0, y0 = int(x) - 90, int(y) - 90                # draw on a small tile, not the whole page
    img = img[y0:y0 + 180, x0:x0 + 180]
    x, y = x - x0, y - y0
    layer = np.full_like(img, 255)
    if kind in ("full", "pencil"):
        dx, dy = rng.integers(-6, 7, 2)
        cv2.ellipse(layer, (int(x + dx), int(y + dy)), (RX - 2, RY - 2), 0, 0, 360, ink, -1, cv2.LINE_AA)
    elif kind == "scribble":                        # zig-zag strokes, spills outside the ring
        n = 14
        ys = np.linspace(y - 48, y + 48, n) + rng.normal(0, 3, n)
        xs = np.where(np.arange(n) % 2, x + 46, x - 46) + rng.normal(0, 7, n)
        cv2.polylines(layer, [np.int32(np.c_[xs, ys])], False, ink, 9, cv2.LINE_AA)
    elif kind == "small":                           # only the middle is filled
        cv2.ellipse(layer, (int(x), int(y)), (40, 40), 0, 0, 360, ink, -1, cv2.LINE_AA)
    elif kind == "erased":                          # rubbed-out pencil: should NOT count
        cv2.ellipse(layer, (int(x), int(y)), (50, 50), 0, 0, 360, int(rng.integers(215, 235)), -1, cv2.LINE_AA)
    np.minimum(img, layer, out=img)


def make_sheet(template, rng, kinds=("full",), p_blank=.1, p_multi=.1, p_erased=0.):
    img, truth = template.copy(), []
    for y in ROW_Y:
        u = rng.random()
        n = 0 if u < p_blank else 2 if u < p_blank + p_multi else 1
        order = rng.permutation(4)
        for c in order[:n]:
            draw_mark(img, COL_X[c], y, str(rng.choice(kinds)), rng)
        if rng.random() < p_erased:
            draw_mark(img, COL_X[order[3]], y, "erased", rng)
        truth.append("".join("ABCD"[c] for c in sorted(order[:n])))
    return img, truth


def photograph(img, rng, tilt=0., angle=0., shadow=0., blur=0., noise=0., jpeg=None, desk=True, scale=1.):
    """Simulate a phone photo. Returns BGR."""
    h, w = img.shape
    m = 160 if desk else 0
    cw, ch = w + 2 * m, h + 2 * m
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + m + np.float32(rng.uniform(-1, 1, (4, 2)) * tilt * w)
    A = np.eye(3); A[:2] = cv2.getRotationMatrix2D((cw / 2, ch / 2), angle, 1 / (1 + abs(np.sin(np.radians(angle))) * .35))
    M = A @ cv2.getPerspectiveTransform(src, dst)
    S = np.diag([scale, scale, 1.])
    size = (int(cw * scale), int(ch * scale))
    out = cv2.warpPerspective(img, S @ M, size, flags=cv2.INTER_AREA, borderValue=70 if desk else 255).astype(np.float32)
    if shadow:
        yy, xx = np.mgrid[0:1:128j, 0:1:128j].astype(np.float32)          # smooth, so small is enough
        t = rng.uniform(0, 2 * np.pi)
        g = np.cos(t) * xx + np.sin(t) * yy
        g = (g - g.min()) / (g.max() - g.min())
        edge = 1 / (1 + np.exp(-(g - rng.uniform(.3, .7)) * 25))      # soft shadow edge
        out *= cv2.resize(np.float32(1 - shadow * (.5 * g + .5 * edge)), size)
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    if noise:
        cv2.setRNGSeed(int(rng.integers(2**31)))
        out += cv2.randn(np.empty_like(out), 0, noise)
    out = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if jpeg:
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], 1)
    return out


def sample(template, condition, rng):
    """One (photo, true answers) pair for a named condition."""
    t = template
    a = rng.uniform(-4, 4)
    if condition == "clean":
        s, y = make_sheet(t, rng); return photograph(s, rng, desk=False), y
    if condition == "tilt":
        s, y = make_sheet(t, rng); return photograph(s, rng, tilt=.06, angle=a * 2, jpeg=85), y
    if condition == "shadow":
        s, y = make_sheet(t, rng); return photograph(s, rng, tilt=.02, angle=a, shadow=.6, noise=3, jpeg=85), y
    if condition == "pencil":
        s, y = make_sheet(t, rng, ("pencil",), p_erased=.2); return photograph(s, rng, tilt=.02, angle=a, shadow=.25, noise=3, jpeg=85), y
    if condition == "sloppy":
        s, y = make_sheet(t, rng, ("full", "scribble", "small"), p_erased=.2); return photograph(s, rng, tilt=.02, angle=a, shadow=.2, noise=3, jpeg=85), y
    if condition == "blur_noise":
        s, y = make_sheet(t, rng); return photograph(s, rng, tilt=.02, angle=a, blur=3, noise=12, jpeg=60, scale=.6), y
    if condition == "hard":
        s, y = make_sheet(t, rng, ("full", "pencil", "scribble", "small"), p_erased=.2)
        return photograph(s, rng, tilt=.05, angle=a * 3, shadow=.5, blur=1.5, noise=6, jpeg=70, scale=.7), y
    if condition in ("rot90", "rot180"):
        s, y = make_sheet(t, rng); p = photograph(s, rng, tilt=.02, angle=a, shadow=.2, noise=3, jpeg=85)
        return cv2.rotate(p, cv2.ROTATE_90_CLOCKWISE if condition == "rot90" else cv2.ROTATE_180), y
    raise ValueError(condition)
