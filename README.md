# Bubble Sheet Checker

<p align="center"><img src="assets/logo.svg" width="160" alt="Bubble Sheet Checker logo"></p>

Reads a photo or scan of a multiple-choice bubble sheet, finds the marked answers and grades them against your answer key.

- Works on scans and phone photos: handles shadows, tilt, and sideways or upside-down pictures.
- Reads pen, pencil, ticks and crosses, and ignores rubbed-out smudges.
- Lists the questions a person should double-check.
- Says so when it cannot read a photo, instead of guessing.

Use it from the **command line** to grade a photo and save the result, or open the **notebook** to see how each step works or grade a whole folder. Both run the same code.

## Install

You need Python 3.9 or later.

```bash
git clone https://github.com/Saad-Hassan25/Bubble-Sheet-Checker.git
cd Bubble-Sheet-Checker
python -m venv .venv
```

Activate the environment:

```bash
.venv\Scripts\Activate.ps1       # Windows PowerShell
source .venv/bin/activate        # macOS / Linux
```

Install the packages:

```bash
pip install -r requirements.txt       # for the command line
pip install matplotlib jupyter        # also needed for the notebook
```

## Use the command line

```bash
python bubble_sheet_checker.py --image "Bubble Sheets Examples/BST1.png" --answers "A,B,A,C,B,D,B,A,C,A"
```

This prints one line per question and the total, `8.75/10` for this sample, and saves the marked-up photo as `graded_sheet.png`. Check by eye any question marked `please check`.

| Option | Meaning |
| --- | --- |
| `--image` | Photo or scan to read (required). |
| `--answers` | Answer key, separated by commas. Leave it out to read the answers without grading. |
| `--questions`, `--choices` | Size of the sheet. Default: 10 questions, 4 choices. |
| `--output` | Where to save the marked-up photo. Default: `graded_sheet.png`. |
| `--json` | Also save the results as a JSON file. |
| `--fill-threshold` | How dark a bubble must be to count as filled, from 0 to 1. Default: 0.28. Lower it if very light pencil is missed. |

## Use the notebook

1. Open `Code/Bubble Sheet Checker.ipynb` in VS Code, or run `jupyter notebook` and open it from there.
2. In the first code cell, set your image and answer key:

   ```python
   IMAGE_PATH = "../Bubble Sheets Examples/BST1.png"
   ANSWER_KEY = ["A", "B", "A", "C", "B", "D", "B", "A", "C", "A"]
   ```

   On Windows, write paths with forward slashes: `"C:/Users/me/sheet.jpg"`.
3. Choose **Run All** and read the result in section 5.

The same cell sets the sheet size and the marking scheme. For 20 questions with choices A to E, use `QUESTIONS = 20` and `OPTIONS = "ABCDE"`.

To grade many sheets, set `FOLDER` in section 6 to the folder that holds the images.

## Reading the result

| Answer | Points |
| --- | --- |
| Correct | +1 |
| Incorrect | -0.25 |
| More than one bubble marked | -0.5 |
| Unanswered | 0 |

The total never goes below 0.

| Ring colour | Meaning |
| --- | --- |
| Green | Correct (or simply marked, if you gave no answer key) |
| Red | Wrong |
| Orange | More than one bubble marked |
| Blue | The right answer, where it was missed |

## How it works

1. **Remove shadows.** It works out how bright the blank paper is in each part of the photo, then compares every spot with the paper around it. A shadow darkens both the paper and the ink, so it cancels out.
2. **Find the bubbles.** It looks for round shapes that are all about the same size. Letters and numbers are smaller, so they are ignored.
3. **Fit a grid.** The bubbles sit in neat rows and columns. It starts from one bubble and its neighbours, guesses the grid, and extends it across the sheet. The grid can tilt and stretch to match the photo. If it does not fit, it stops instead of guessing.
4. **Find the right way up.** The question numbers are printed to the left of column A. If they appear on another side, the photo is turned, so the grid is turned to match.
5. **Measure the ink.** It checks how dark the inside of each bubble is, and subtracts what an empty bubble in the same column looks like. That way the printed letter does not count as a mark.
6. **Decide.** A dark bubble is the answer, no dark bubble means unanswered, and two dark bubbles make the question invalid. Unclear marks are flagged for a person to check.
7. **Grade.** It compares the answers with your key, adds up the points and draws coloured rings on the sheet.

## Taking a good photo

- Get every bubble in the picture, and the question numbers too. The numbers show which way up the sheet is.
- Keep the sheet in focus and reasonably flat.

If a sheet cannot be read, the message says why. Usually part of it is cut off or blurred, or the number of questions or choices is set wrong.

## Tests

The tests cover the sample sheets, one real photo, simulated phone photos, the command line and the notebook.

```bash
pip install pytest matplotlib ipython
python -m pytest tests
```

## What is in this project

```text
bubble_sheet_checker.py     The program: detector and command line
Code/                       The notebook
Bubble Sheets Examples/     One blank and two filled sample sheets
tests/                      Tests
assets/logo.svg             Logo
requirements.txt            Packages the program needs
```
