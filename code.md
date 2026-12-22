---
layout: default
title: Code and Statement
kicker: Reproducibility
subtitle: Repository details, how to run the code, sources and AI use statement.
---

## 1. Repository

<div class="panel">
  <p><strong>GitHub repository:</strong> <a href="https://github.com/nabla00/scientific-programming" target="_blank" rel="noopener">github.com/nabla00/scientific-programming</a></p>
  <p><strong>Language and libraries:</strong> Python 3, NumPy, scikit-learn, Matplotlib, XGBoost, Polars</p>
</div>

## 2. How to Run It

The `laboratories` folder has four sub folders: `lab1`, `lab2`, `lab3` and `project`. Each one contains a single self contained `main.py` at `src/[NAME]/main.py`, where `[NAME]` is the folder name.

```bash
git clone https://github.com/nabla00/scientific-programming.git
cd scientific-programming/laboratories/[NAME]

# Option 1
uv run src/[NAME]/main.py

# Option 2
make
```

## 3. Sources and References

[1] I. Yeh, "Default of Credit Card Clients," UCI Machine Learning Repository, 2009. [Online]. Available: <https://doi.org/10.24432/C55S3H>. Licensed under CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.

[2] T. Chen and C. Guestrin, “XGBoost,” Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. ACM, pp. 785–794, Aug. 13, 2016. doi: 10.1145/2939672.2939785.

[3] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," arXiv, 2012, doi: 10.48550/ARXIV.1201.0490.

[4] "EEE213 Scientific Programming, Lecture Notes, Weeks 1-15", Izmir Katip Celebi University, 2026.

## 4. AI-Use Statement

### Gemini (Google)

**Used for:** creating the initial GitHub Pages site, the code for the laboratories (lab1 to lab3) and the Week 10 slides; researching models and datasets for the project; explaining systems so that I could understand them better; and, at the very end, checking the project code written by Qwen and fixing its bugs.

**How it was checked:** the code for laboratories 1 to 3 was read and rewritten by hand as my own reinterpretation, and the Week 10 slides were recreated from scratch.

### Claude (Anthropic)

**Used for:** updating the GitHub Pages site, updating the project code and adding improvements, adding the Matplotlib plot to the lab 3 script, and helping to draft the answers to the questions in the project documents.

**How it was checked:** the code was read and understood, although the final version was not changed by hand. The answers were rewritten by me, and parts of the GitHub Pages site were rewritten.

### Qwen (Alibaba)

**Used for:** creating the Python code for the project.

**How it was checked:** after being fixed by Gemini and improved by Claude, the code was checked and understood by me.
