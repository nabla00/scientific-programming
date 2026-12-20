---
layout: default
title: Code and Statement
kicker: Reproducibility
subtitle: Repository details, how to run the code, and sources.
---

## 1. Repository

<div class="panel">
  <p><strong>GitHub repository:</strong> <a href="https://github.com/nabla00/scientific-programming" target="_blank" rel="noopener">github.com/nabla00/scientific-programming</a></p>
  <p><strong>Language and libraries:</strong> Python 3, NumPy, scikit-learn, Matplotlib, XGBoost, Polars</p>
</div>

## 2. How to Run It

The `laboratories` folder has four folders: `lab1`, `lab2`, `lab3` and `project`. Each one contains a single self-contained `main.py` at `src/[NAME]/main.py`, where `[NAME]` is the folder name.

```bash
git clone https://github.com/nabla00/scientific-programming.git
cd scientific-programming/laboratories/[NAME]

# Option 1
uv run src/[NAME]/main.py

# Option 2
make
```

## 3. Sources and References

1. Yeh, I-C. (2009). *Default of Credit Card Clients* [dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C55S3H>. CC BY 4.0.
2. Yageo RC0603FR-0710KL (10 kΩ resistor) and Murata GRM188R71E105KA12D (1 µF capacitor) datasheets.
3. Chen, T. and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD '16.
4. Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12.
5. Course lecture notes, Weeks 6–12.
