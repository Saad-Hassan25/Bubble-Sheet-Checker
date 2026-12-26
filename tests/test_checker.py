"""Tests for the detector, the command line and the notebook.

Run from the project folder:  python -m pytest tests
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot
import numpy as np
import pytest

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bubble_sheet_checker as bsc
import synth

SHEETS = ROOT / "Bubble Sheets Examples"
KEY = list("ABACBDBACA")
PHOTO = dict(tilt=.03, shadow=.3, noise=3, jpeg=85)


@pytest.fixture(scope="module", params=synth.STYLES)
def template(request):
    return synth.blank_template(SHEETS, request.param)


# --- real images ---

@pytest.mark.parametrize("name, expected", [
    ("BST0.png", [""] * 10), ("BST1.png", list("ABACBDBACB")), ("BST2.png", list("BCABADBCAD"))])
def test_example_sheets(name, expected):
    reading = bsc.read_sheet(SHEETS / name)
    assert reading.answers == expected
    assert reading.review == [] and reading.notes == []


def test_real_photo():
    """A real phone photo (only 203 px wide) with question 7 marked twice."""
    reading = bsc.read_sheet(ROOT / "tests" / "real_photo.png")
    assert reading.answers == ["A", "B", "A", "C", "B", "D", "BC", "A", "C", "B"]


# --- simulated photos ---

@pytest.mark.parametrize("condition", synth.CONDITIONS)
def test_simulated_photos(template, condition):
    for seed in range(3):
        img, truth = synth.sample(template, condition, np.random.default_rng(seed))
        assert bsc.read_sheet(img).answers == truth, f"seed {seed}"


@pytest.mark.parametrize("strokes", [
    [[(-30, 0), (-8, 28), (38, -36)]], [[(-34, -34), (34, 34)], [(-34, 34), (34, -34)]]], ids=["tick", "cross"])
@pytest.mark.parametrize("ink", [30, 120], ids=["pen", "pencil"])
def test_ticks_and_crosses_are_read_and_flagged(template, strokes, ink):
    rng = np.random.default_rng(2)
    sheet, columns = template.copy(), rng.integers(0, 4, 10)
    for c, y in zip(columns, synth.ROW_Y):
        for s in strokes:
            cv2.polylines(sheet, [np.int32(s) + (synth.COL_X[c], y)], False, ink, 9, cv2.LINE_AA)
    reading = bsc.read_sheet(synth.photograph(sheet, rng, **PHOTO))
    assert reading.answers == ["ABCD"[c] for c in columns]
    assert reading.review == list(range(1, 11))


@pytest.mark.parametrize("column", range(4))
def test_whole_column_filled(template, column):
    """No empty bubble is left in that column to compare with."""
    rng, sheet = np.random.default_rng(column), template.copy()
    for y in synth.ROW_Y:
        synth.draw_mark(sheet, synth.COL_X[column], y, "full", rng)
    assert bsc.read_sheet(synth.photograph(sheet, rng, **PHOTO)).answers == ["ABCD"[column]] * 10


def test_cropped_question_numbers_are_noted(template):
    rng = np.random.default_rng(0)
    sheet, truth = synth.make_sheet(template, rng)
    reading = bsc.read_sheet(sheet[330:2060, 390:])
    assert reading.answers == truth
    assert reading.notes


# --- other sheet sizes ---

def make_custom_sheet(questions, options, seed=0):
    """A drawn sheet of any size, photographed. Returns (photo, true answers)."""
    rng = np.random.default_rng(seed)
    img = np.full((260 + 110 * questions, 420 + 230 * len(options)), 255, np.uint8)
    truth = rng.integers(0, len(options), questions)
    for q, answer in enumerate(truth):
        y = 200 + 110 * q
        cv2.putText(img, f"{q + 1}.", (60, y + 14), 0, 1.3, 0, 4, cv2.LINE_AA)
        for c, letter in enumerate(options):
            x = 347 + 230 * c
            cv2.circle(img, (x, y), 38, 0, 5, cv2.LINE_AA)
            cv2.putText(img, letter, (x - 13, y + 13), 0, 1.1, 0, 4, cv2.LINE_AA)
            if c == answer:
                cv2.circle(img, (x, y), 35, 30, -1, cv2.LINE_AA)
    return synth.photograph(img, rng, **PHOTO), [options[a] for a in truth]


@pytest.mark.parametrize("questions, options", [(5, "ABCD"), (20, "ABCDE"), (25, "ABC"), (30, "ABCD"), (40, "ABCD")])
@pytest.mark.parametrize("upside_down", [False, True])
def test_other_sheet_sizes(questions, options, upside_down):
    img, truth = make_custom_sheet(questions, options)
    if upside_down:
        img = cv2.rotate(img, cv2.ROTATE_180)
    assert bsc.read_sheet(img, questions, options).answers == truth


def test_wrong_sheet_size_is_refused():
    img, _ = make_custom_sheet(20, "ABCDE")
    for questions, options in ((10, "ABCDE"), (19, "ABCDE"), (20, "ABCD"), (21, "ABCDE")):
        with pytest.raises(bsc.SheetNotFound):
            bsc.read_sheet(img, questions, options)


def test_cut_off_row_is_refused(template):
    """Reading on would shift every answer by one question."""
    for part in (template[510:], template[:1850]):
        with pytest.raises(bsc.SheetNotFound):
            bsc.read_sheet(part)


# --- things that are not a readable sheet ---

def test_not_a_sheet():
    rng = np.random.default_rng(0)
    circles = np.full((1200, 900), 255, np.uint8)
    for x, y in rng.integers(0, 900, (80, 2)):
        cv2.circle(circles, (int(x), int(y)), 25, 0, 3)
    half = synth.blank_template(SHEETS, "BST1")[:1200]
    for img in (np.full((900, 700), 255, np.uint8), rng.integers(0, 255, (900, 700), np.uint8), circles, half):
        with pytest.raises(bsc.SheetNotFound):
            bsc.read_sheet(img)


def test_unreadable_file(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Not a readable image"):
        bsc.read_sheet(bad)


@pytest.mark.parametrize("quarter_turns", range(4))
def test_square_grid_in_every_rotation(quarter_turns):
    """5 questions with 5 choices also fits sideways, so only the numbers tell which way is up."""
    img, truth = make_custom_sheet(5, "ABCDE")
    assert bsc.read_sheet(np.rot90(img, quarter_turns).copy(), 5, "ABCDE").answers == truth


# --- grading ---

def reading_of(answers):
    return bsc.Reading(answers, [], [], "ABCD", np.zeros((len(answers), 4)), None, None, None)


def test_marking_scheme():
    report = bsc.grade(reading_of(["A", "B", "A", "C", "B", "D", "BC", "", "C", "B"]), KEY)
    assert (report.correct, report.incorrect, report.invalid, report.unanswered) == (7, 1, 1, 1)
    assert report.score == 7 - .25 - .5 and report.maximum_score == 10


def test_score_never_negative():
    assert bsc.grade(reading_of(["AB"] * 10), KEY).score == 0


def test_key_length_is_checked():
    with pytest.raises(ValueError, match="key has 3"):
        bsc.grade(reading_of(["A"] * 10), KEY[:3])


@pytest.mark.parametrize("full_size", [False, True])
def test_overlay_lands_on_the_marked_bubbles(full_size):
    reading = bsc.read_sheet(SHEETS / "BST1.png")
    photo = bsc.load_image(SHEETS / "BST1.png") if full_size else None
    out = bsc.draw_result(reading, bsc.grade(reading, KEY), photo).astype(int)
    assert out.shape[0] == (5000 if full_size else bsc.WORK_SIZE)
    green = (out[..., 1] - out[..., 2] > 60) & (out[..., 1] - out[..., 0] > 60)
    _, _, _, centres = cv2.connectedComponentsWithStats(green.astype(np.uint8))
    scale = out.shape[0] / synth.H
    for q, a in enumerate(reading.answers[:9]):  # question 10 is wrong on purpose
        want = np.array([synth.COL_X["ABCD".index(a)], synth.ROW_Y[q]]) * scale
        assert np.linalg.norm(centres[1:] - want, axis=1).min() < 3 * scale


# --- command line ---

def test_command_line(tmp_path, capsys):
    image, data = tmp_path / "نتيجة" / "graded.png", tmp_path / "report.json"      # non-English folder name
    assert bsc.main(["--image", str(SHEETS / "BST1.png"), "--answers", ",".join(KEY),
                     "--output", str(image), "--json", str(data)]) == 0
    assert "Score: 8.75/10" in capsys.readouterr().out
    assert bsc.load_image(image).shape == (5000, 4000, 3)
    report = json.loads(data.read_text(encoding="utf-8"))
    assert report["score"] == 8.75 and report["maximum_score"] == 10
    assert [q["selected"] for q in report["questions"]] == list("ABACBDBACB")
    assert {"question", "expected", "score", "fill_ratios"} <= set(report["questions"][0])


def test_command_line_without_a_key(tmp_path, capsys):
    bsc.main(["--image", str(ROOT / "tests" / "real_photo.png"), "--output", str(tmp_path / "out.jpg")])
    text = capsys.readouterr().out
    assert "Q01: A" in text and "Q07: Invalid (BC)" in text and "Score" not in text


@pytest.mark.parametrize("extra, message", [
    (["--answers", "A,B"], "has 2 answers"), (["--answers", "A,B,Z"], "Invalid answer key"),
    (["--choices", "1"], "--choices"), (["--questions", "2"], "at least 3"),
    (["--fill-threshold", "2"], "--fill-threshold"), (["--output", "x.abc"], "Cannot save")])
def test_command_line_errors(extra, message):
    with pytest.raises(ValueError, match=message):
        bsc.main(["--image", str(SHEETS / "BST1.png"), *extra])


# --- notebook ---

def test_notebook_runs(monkeypatch, capsys):
    pytest.importorskip("IPython")
    cells = json.loads((ROOT / "Code" / "Bubble Sheet Checker.ipynb").read_text(encoding="utf-8"))["cells"]
    monkeypatch.chdir(ROOT / "Code")
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda: matplotlib.pyplot.close("all"))
    names = {"__name__": "notebook"}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), names)
    assert "Score: 8.75/10" in capsys.readouterr().out
