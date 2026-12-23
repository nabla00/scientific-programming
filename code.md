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

The `laboratories` folder has four subfolders: `lab1`, `lab2`, `lab3` and `project`. Each contains a single self-contained `main.py` file at `src/[NAME]/main.py`, where `[NAME]` is the folder name, which is run using `uv`. The only random seed used is `66`.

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

### Gemini by Google

**Used For**: Creating the initial GitHub Pages site, the code for laboratories 1 to 3, and the Week 10 slides; researching models and datasets for the project; explaining models and code so they could be understood better; checking the project code created by Qwen to fix bugs; and helping create the slides for the project presentation.

**How it was checked**: The code for laboratories 1 to 3 was rewritten by hand, the Week 10 slides were recreated by hand, the explanations were verified through regular web searches, and the project presentation slides were checked thoroughly by hand.

### Claude by Anthropic

**Used For**: Updating the GitHub Pages site, updating the project code to add improvements, adding the Matplotlib plot to the laboratory 3 script, and helping draft answers to the project Google Forms.

**How it was checked**: The code was read, understood, and checked by hand, although the final version was not edited by hand. The form answers were treated as drafts and rewritten, and the GitHub Pages site was read and partially updated by hand.

### Qwen by Alibaba

**Used For**: Creating the initial starter Python code for the project.

**How it was checked**: After bug fixes by Gemini and improvements by Claude, the code was read, understood, and checked by hand.

