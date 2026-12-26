#!/usr/bin/env python3
"""Grade a multiple-choice bubble sheet from a photo or scan.

1. load_gray, flatten_light    remove shadows
2. find_candidates             find round shapes of one common size
3. fit_grid                    fit a perspective grid of questions x choices through them
4. fix_rotation                use the printed question numbers to find the right way up
5. cut_bubbles, measure        measure the ink inside every bubble
6. decide, grade, draw_result  pick the answers, score them, mark up the photo

`read_sheet` runs steps 1 to 5 and decides the answers.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

QUESTIONS = 10        # default number of rows
OPTIONS = "ABCD"      # default choices, one letter per column
WORK_SIZE = 1200      # long side (px) used for processing
CELL = 64             # row spacing (px) of the straightened grid

FILLED = .28          # fill at or above this: a filled bubble
STROKE = .10          # ink at or above this: a tick or cross (accepted, but flagged)
DOUBTFUL = .18        # fill between DOUBTFUL and FILLED: flagged

MARKS = {"correct": 1, "incorrect": -.25, "invalid": -.5, "unanswered": 0}


class SheetNotFound(ValueError):
    """Raised when no bubble grid can be located, instead of guessing."""


def load_image(path):
    """Read an image file in colour. Handles non-English characters in Windows paths."""
    try:
        data = np.fromfile(str(path), np.uint8)
    except OSError as error:
        raise ValueError(f"Could not open {path}: {error.strerror}") from error
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ValueError(f"Not a readable image: {path}")
    return img


def load_gray(source):
    """Take a path or a BGR/gray array and return a gray image at working size."""
    img = source if isinstance(source, np.ndarray) else load_image(source)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = WORK_SIZE / max(img.shape)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)


def flatten_light(gray):
    """Darkness map: 0 = paper, 1 = black, with shadows divided out."""
    small = cv2.resize(gray, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    # Closing removes everything darker than its surroundings (ink), leaving only the paper.
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    paper = cv2.GaussianBlur(paper, (0, 0), 4)
    paper = cv2.resize(paper, gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    lit = cv2.divide(gray, np.maximum(paper, 1), scale=255)      # stays 8-bit, so it is fast
    return cv2.bitwise_not(lit).astype(np.float32) / 255


def find_candidates(dark):
    """Contours that look like bubbles: elliptical and all about the same size."""
    binary = (cv2.GaussianBlur(dark, (3, 3), 0) > .25).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    shapes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 10 or max(w, h) > WORK_SIZE / 8 or max(w, h) > 2.2 * min(w, h):
            continue
        area = cv2.contourArea(c)
        hull = cv2.contourArea(cv2.convexHull(c))
        (cx, cy), axes, _ = cv2.minAreaRect(c)
        ellipse = np.pi / 4 * axes[0] * axes[1]
        if area > .9 * hull and .88 < area / ellipse < 1.12:
            shapes.append((cx, cy, np.sqrt(area / np.pi), c))
    if not shapes:
        return np.empty((0, 2), np.float32), []
    shapes.sort(key=lambda s: -s[2])
    xy, r = np.array([s[:2] for s in shapes]), np.array([s[2] for s in shapes])
    gap = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    outer = ~np.tril(gap <= r[None], -1).any(1)                 # skip anything inside a larger shape
    kept, r = [s for s, o in zip(shapes, outer) if o], r[outer]
    votes = (np.abs(r[:, None] / r[None] - 1) < .3).sum(0) * r  # common and large: beats small letters
    ok = np.abs(r / np.median(r[votes == votes.max()]) - 1) < .35
    kept = [k for k, o in zip(kept, ok) if o]
    return np.float32([k[:2] for k in kept]), [k[3] for k in kept]


def project(H, pts):
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


def grow_grid(points, seed, u, v, size):
    """Give every point an integer (column, row), starting from one bubble and two steps."""
    H = np.array([[u[0], v[0], seed[0]], [u[1], v[1], seed[1]], [0, 0, 1]], np.float64)
    used, reaches = 0, [1.6, 2.6]
    while reaches[-1] < size:                    # look about twice as far each time
        reaches.append(2 * reaches[-1] - .6)
    for reach in reaches + reaches[-1:]:
        try:
            pos = project(np.linalg.inv(H), points)
        except np.linalg.LinAlgError:
            return None
        ij = np.round(pos)
        ok = (np.abs(pos - ij).max(1) < .22) & (np.abs(pos).max(1) < reach)
        if ok.sum() < 4 or np.ptp(ij[ok], axis=0).min() < 1:
            return None
        if ok.sum() < 8:                         # too few for perspective: affine step first
            A, *_ = np.linalg.lstsq(np.c_[ij[ok], np.ones(ok.sum())], points[ok], rcond=None)
            H = np.vstack([A.T, [0, 0, 1]])
        else:
            Hn, _ = cv2.findHomography(np.float32(ij[ok]), points[ok], 0)
            if Hn is None:
                return None
            H = Hn
        used = ok
    return H, np.int32(ij), used


def fit_grid(points, rows, cols):
    """Find the rows x cols perspective grid that explains the most bubbles.

    Returns (H, index): H maps (column, row) to the image, index is each point's cell or -1.
    """
    if len(points) < rows * cols * .4:
        raise SheetNotFound(f"Only {len(points)} bubble-like shapes found, expected {rows * cols}.")
    dist = np.linalg.norm(points[:, None] - points[None], axis=2)
    near = np.argsort(dist, axis=1)[:, 1:9]
    seeds = np.argsort(np.linalg.norm(points - np.median(points, axis=0), axis=1))[:8]
    best, best_n = None, 0
    for s in seeds:
        for a, b in combinations(near[s], 2):
            if best_n >= .95 * rows * cols:      # good enough: stop guessing
                break
            u, v = points[a] - points[s], points[b] - points[s]
            sin = (u[0] * v[1] - u[1] * v[0]) / (np.linalg.norm(u) * np.linalg.norm(v))
            if abs(sin) < .85:                   # the two steps must be roughly perpendicular
                continue
            grown = grow_grid(points, points[s], *((u, v) if sin > 0 else (v, u)), max(rows, cols))
            if grown is None:
                continue
            H, ij, ok = grown
            for turned in (False, True):         # the long side may run along either step
                R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.]]) if turned else np.eye(3)
                cr = np.int32(np.round(ij @ R[:2, :2]))
                n, off = best_window(cr[ok], rows, cols)
                if n > best_n:
                    T = np.array([[1, 0, off[0]], [0, 1, off[1]], [0, 0, 1.]])
                    idx = cr - off
                    inside = ok & (idx >= 0).all(1) & (idx < (cols, rows)).all(1)
                    best, best_n = (H @ R @ T, np.where(inside, idx[:, 1] * cols + idx[:, 0], -1)), n
    if best_n < .6 * rows * cols:
        raise SheetNotFound(f"Could not fit a {rows}x{cols} grid (matched {best_n} bubbles).")
    H, index = best
    m = index >= 0
    H, _ = cv2.findHomography(np.float32(np.c_[index[m] % cols, index[m] // cols]), points[m], 0)
    check_edges(points, H, index, rows, cols)
    return H, index


def check_edges(points, H, index, rows, cols):
    """Refuse a grid that could be shifted by a row or column, which would misread every answer."""
    seen = index[index >= 0]
    if len(np.unique(seen // cols)) < rows or len(np.unique(seen % cols)) < cols:
        raise SheetNotFound(f"A whole row or column of the {rows}x{cols} grid is missing. Is part of the sheet cut off?")
    pos = project(np.linalg.inv(H), points[index < 0]) if (index < 0).any() else np.empty((0, 2))
    c, r = np.round(pos).T
    on_grid = np.abs(pos - np.round(pos)).max(1) < .15
    in_rows, in_cols = (r >= 0) & (r < rows), (c >= 0) & (c < cols)
    extra_row = max((on_grid & in_cols & (r == k)).sum() for k in (-1, rows)) >= max(2, cols / 2)
    extra_col = max((on_grid & in_rows & (c == k)).sum() for k in (-1, cols)) >= max(2, rows / 2)
    if extra_row or extra_col:
        raise SheetNotFound(f"The sheet has more bubbles than {rows} questions x {cols} choices. Check the sheet size.")


def best_window(cr, rows, cols):
    """Offset of the rows x cols window that holds the most distinct cells."""
    cells = np.unique(cr, axis=0)
    lo = cells.min(0)
    grid = np.zeros(cells.max(0) - lo + 1, np.int32)
    grid[tuple((cells - lo).T)] = 1
    pad = np.pad(grid, ((cols - 1,) * 2, (rows - 1,) * 2))
    s = np.pad(pad.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    counts = s[cols:, rows:] - s[:-cols, rows:] - s[cols:, :-rows] + s[:-cols, :-rows]
    k = np.unravel_index(counts.argmax(), counts.shape)
    return int(counts[k]), np.array(k) - (cols - 1, rows - 1) + lo


def has_number(patches):
    """True for each patch showing dark text surrounded by clean paper."""
    edge = np.concatenate([patches[:, 0], patches[:, -1], patches[:, :, 0], patches[:, :, -1]], axis=1)
    return (edge.mean(1) < .08) & (patches.max((1, 2)) > .4)


def fix_rotation(dark, H, index, rows, cols):
    """Turn the grid the right way up. Returns (H, index, sure).

    The question numbers are printed left of column A, so the side with text is the left.
    """
    half = np.array([[-1, 0, cols - 1], [0, -1, rows - 1], [0, 0, 1.]])
    turns = [np.eye(3), half]
    if rows == cols:                             # a square grid also fits sideways
        quarter = np.array([[0, 1, 0], [-1, 0, cols - 1], [0, 0, 1.]])
        turns += [quarter, half @ quarter]
    y = np.arange(rows)[:, None, None] + np.linspace(-.22, .22, 15)[None, :, None]
    x = np.linspace(-1.48, -1.02, 25)[None, None, :]
    left = np.stack(np.broadcast_arrays(x, y), -1).reshape(-1, 2)
    found = np.array([has_number(cv2.remap(dark, project(H @ t, left)[:, None], None, cv2.INTER_LINEAR,
                                           borderValue=1.).reshape(rows, 15, 25)).sum() for t in turns])
    second, first = np.sort(found)[-2:]
    sure = first - second >= rows * .3
    if sure:
        turn = turns[found.argmax()]
    else:                                        # no numbers visible: assume the photo is upright
        middle = [((cols - 1) / 2, 0), ((cols - 1) / 2, rows - 1)]
        turn = max(turns, key=lambda t: np.diff(project(H @ t, middle)[:, 1])[0])
    cells = np.c_[index % cols, index // cols, np.ones_like(index)] @ np.linalg.inv(turn).T
    cells = np.int32(np.round(cells))
    return H @ turn, np.where(index >= 0, cells[:, 1] * cols + cells[:, 0], -1), bool(sure)


def cut_bubbles(dark, H, index, points, contours, rows, cols):
    """Return a straightened, centred patch per bubble, the bubble radii and the grid steps in it."""
    steps = [np.median(np.linalg.norm(np.diff(project(H, np.indices((cols, rows)).T.reshape(-1, 2))
                                              .reshape(rows, cols, 2), axis=a), axis=2)) for a in (1, 0)]
    cw, ch = CELL * steps[0] / steps[1], CELL
    m = np.flatnonzero(index >= 0)
    inv = np.linalg.inv(H)
    boxes = [project(inv, contours[i]) for i in m]
    rx, ry = np.median([np.ptp(b, axis=0) / 2 for b in boxes], axis=0) * (cw, ch)
    # Centre on the detected bubble where there is one; this absorbs curled paper.
    centre = np.float32([(k % cols, k // cols) for k in range(rows * cols)])
    centre[index[m]] = np.clip([(b.min(0) + b.max(0)) / 2 for b in boxes],
                               centre[index[m]] - .15, centre[index[m]] + .15)
    half = int(np.ceil(max(rx, ry)))
    off = np.arange(-half, half + 1)
    oy, ox = np.meshgrid(off / ch, off / cw, indexing="ij")
    grid = centre[:, None, None] + np.stack([ox, oy], -1)[None]
    n = len(off)
    maps = project(H, grid.reshape(-1, 2)).reshape(-1, n, 2)
    return cv2.remap(dark, maps, None, cv2.INTER_LINEAR).reshape(-1, n, n), (rx, ry), (cw, ch)


def above_empty(values):
    """Subtract what an empty bubble in the same column looks like (its printed letter)."""
    empty = np.sort(values, axis=0)[: max(1, len(values) // 4)].mean(0)
    empty = np.minimum(empty, np.median(empty) + .08)            # guards a column with no empties
    return np.clip((values - empty) / (1 - empty), 0, 1)


def measure(patches, radii, rows, cols):
    """Two values per bubble, 0..1: `fill` = average darkness, `ink` = share covered by real ink."""
    n = patches.shape[1]
    yy, xx = np.mgrid[:n, :n] - n // 2
    inner = patches[:, (xx / radii[0]) ** 2 + (yy / radii[1]) ** 2 < .72 ** 2]
    fill = above_empty(inner.mean(1).reshape(rows, cols))
    ink = above_empty((inner > .35).mean(1).reshape(rows, cols))
    return fill, ink


def decide(fill, ink, options=OPTIONS, filled=FILLED):
    """Turn measurements into answers ('' = blank, 'BC' = two marks) and questions to double-check."""
    dark, stroke = fill >= filled, ink >= STROKE
    marked = (dark | stroke) & (fill >= .5 * fill.max(1, keepdims=True))     # solid mark beats a smudge
    solid = marked & (fill >= filled + .05)
    unsure = (dark | stroke | (fill >= min(DOUBTFUL, filled))) & ~solid
    answers = ["".join(o for o, m in zip(options, row) if m) for row in marked]
    return answers, [int(q) + 1 for q in np.flatnonzero(unsure.any(1))]


@dataclass
class Reading:
    """What was read from one sheet."""

    answers: list[str]       # one string per question: 'A', '' (blank) or 'BC' (several)
    review: list[int]        # question numbers a person should look at
    notes: list[str]         # anything else worth knowing
    options: str             # the choices, e.g. 'ABCD'
    fill: np.ndarray         # how dark each bubble is (0..1), rows x columns
    image: np.ndarray        # gray image at working size
    H: np.ndarray            # maps (column, row) to that image
    radii: tuple             # bubble radius in column / row steps


def read_sheet(source, questions=QUESTIONS, options=OPTIONS, filled=FILLED):
    """Photo or scan in, answers out. Raises SheetNotFound if there is no readable grid."""
    rows, cols = questions, len(options)
    if rows < 3 or cols < 2:
        raise ValueError("A sheet needs at least 3 questions and 2 choices.")
    gray = load_gray(source)
    dark = flatten_light(gray)
    points, contours = find_candidates(dark)
    H, index = fit_grid(points, rows, cols)
    H, index, sure = fix_rotation(dark, H, index, rows, cols)
    patches, (rx, ry), (cw, ch) = cut_bubbles(dark, H, index, points, contours, rows, cols)
    fill, ink = measure(patches, (rx, ry), rows, cols)
    answers, review = decide(fill, ink, options, filled)
    notes = [] if sure else ["Question numbers not visible: assumed the photo is upright."]
    return Reading(answers, review, notes, options, fill, gray, H, (rx / cw, ry / ch))


@dataclass
class QuestionResult:
    """The detected choice and score for one question."""

    question: int
    selected: str            # a letter, 'Unanswered' or 'Invalid' (several marks)
    marked: str              # every marked letter, e.g. 'BC'
    expected: str | None
    status: str              # a key of MARKS, or 'marked' when there is no answer key
    score: float
    needs_review: bool
    fill_ratios: dict[str, float]


@dataclass
class GradeReport:
    """The machine-readable result of grading a sheet."""

    questions: list[QuestionResult]
    correct: int
    incorrect: int
    invalid: int
    unanswered: int
    score: float
    maximum_score: float
    notes: list[str]


def grade(reading, answers=None, marks=MARKS):
    """Score a reading against the answer key. Without a key, only report what was marked."""
    if answers is not None and len(answers) != len(reading.answers):
        raise ValueError(f"The key has {len(answers)} answers but the sheet has {len(reading.answers)} questions.")
    results = []
    for i, marked in enumerate(reading.answers):
        expected = answers[i] if answers is not None else None
        status = ("unanswered" if not marked else "invalid" if len(marked) > 1 else
                  "marked" if expected is None else "correct" if marked == expected else "incorrect")
        results.append(QuestionResult(
            question=i + 1,
            selected={"unanswered": "Unanswered", "invalid": "Invalid"}.get(status, marked),
            marked=marked,
            expected=expected,
            status=status,
            score=0. if expected is None else float(marks[status]),
            needs_review=i + 1 in reading.review,
            fill_ratios={o: round(float(v), 3) for o, v in zip(reading.options, reading.fill[i])},
        ))
    count = {s: sum(r.status == s for r in results) for s in MARKS}
    return GradeReport(results, **count, score=max(0., sum(r.score for r in results)),
                       maximum_score=0. if answers is None else float(marks["correct"] * len(answers)),
                       notes=list(reading.notes))


def format_report(report):
    """The result as text, one line per question."""
    lines = []
    for r in report.questions:
        line = f"Q{r.question:02}: {r.selected}" + (f" ({r.marked})" if r.status == "invalid" else "")
        if r.expected is not None:
            line += f" | key: {r.expected} | {r.score:+.2f}"
        lines.append(line + (" | please check" if r.needs_review else ""))
    if report.maximum_score:
        lines.append(f"\nScore: {report.score:.2f}/{report.maximum_score:g} | correct: {report.correct}, "
                     f"incorrect: {report.incorrect}, invalid: {report.invalid}, unanswered: {report.unanswered}")
    return "\n".join(lines + [f"Note: {n}" for n in report.notes])


COLOURS = {"correct": (60, 170, 60), "marked": (60, 170, 60), "incorrect": (50, 50, 220),
           "invalid": (0, 140, 255), "key": (220, 130, 0)}       # BGR


def draw_result(reading, report, image=None):
    """Outline the marked bubbles on the photo, plus the right answer where it was missed.

    Pass the original photo as `image` to draw on it in colour and at full size.
    """
    if image is None:
        image = reading.image
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    zoom = np.array(out.shape[1::-1]) / reading.image.shape[1::-1]
    t = np.linspace(0, 2 * np.pi, 60)
    ring = np.c_[np.cos(t), np.sin(t)] * reading.radii

    def outline(letter, row, colour, size, width):
        pts = project(reading.H, ring * size + (reading.options.index(letter), row)) * zoom
        cv2.polylines(out, [np.int32(pts * 8)], True, COLOURS[colour], max(1, round(width * zoom[0])), cv2.LINE_AA, 3)

    for row, r in enumerate(report.questions):
        for letter in r.marked:
            outline(letter, row, r.status, 1.25, 5)
        if r.expected is not None and r.status != "correct":
            outline(r.expected, row, "key", 1.5, 2)
    return out


def option_labels(choices):
    if not 2 <= choices <= 26:
        raise ValueError("--choices must be between 2 and 26.")
    return "".join(chr(ord("A") + i) for i in range(choices))


def parse_answers(value, questions, options):
    """Validate a comma-separated answer key."""
    if not value:
        return None
    answers = [a.strip().upper() for a in value.split(",") if a.strip()]
    invalid = [a for a in answers if len(a) != 1 or a not in options]
    if invalid:
        raise ValueError(f"Invalid answer key entries: {', '.join(invalid)}")
    if len(answers) != questions:
        raise ValueError(f"The answer key has {len(answers)} answers, but --questions is {questions}.")
    return answers


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        ok, data = cv2.imencode(path.suffix or ".png", image)
    except cv2.error:
        ok = False
    if not ok:
        raise ValueError(f"Cannot save an image as '{path.name}'. Use a name ending in .png or .jpg.")
    data.tofile(str(path))


def build_parser():
    parser = argparse.ArgumentParser(description="Grade a multiple-choice bubble sheet from a photo or scan.")
    parser.add_argument("--image", required=True, type=Path, help="Path to a bubble-sheet image.")
    parser.add_argument("--answers", help="Comma-separated key, for example: A,B,A,C")
    parser.add_argument("--questions", type=int, default=QUESTIONS, help="Number of questions (default: %(default)s).")
    parser.add_argument("--choices", type=int, default=len(OPTIONS), help="Choices per question (default: %(default)s).")
    parser.add_argument("--fill-threshold", type=float, default=FILLED,
                        help="How dark a bubble must be to count as filled, 0 to 1 (default: %(default)s).")
    parser.add_argument("--output", type=Path, default=Path("graded_sheet.png"), help="Annotated image destination.")
    parser.add_argument("--json", dest="json_output", type=Path, help="Optional JSON report destination.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not 0 < args.fill_threshold < 1:
        raise ValueError("--fill-threshold must be between 0 and 1.")
    options = option_labels(args.choices)
    answers = parse_answers(args.answers, args.questions, options)
    image = load_image(args.image)
    reading = read_sheet(image, args.questions, options, args.fill_threshold)
    report = grade(reading, answers)
    save_image(args.output, draw_result(reading, report, image))
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    print(format_report(report))
    print(f"Annotated image: {args.output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
