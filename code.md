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

[1] I.-C. Yeh, "Default of Credit Card Clients," UCI Machine Learning Repository, 2009. [Online]. Available: <https://doi.org/10.24432/C55S3H>. Licensed under CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.

[2] Yageo Corporation, "RC0603FR-0710KL: 10 kΩ, 1%, thick film chip resistor," datasheet.

[3] Murata Manufacturing Co., Ltd., "GRM188R71E105KA12D: 1 µF multilayer ceramic capacitor," datasheet.

[4] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining*, San Francisco, CA, USA, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.

[5] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.

[6] "EEE213 Scientific Programming, lecture notes, Weeks 6–12," Izmir Katip Celebi University, 2026.
