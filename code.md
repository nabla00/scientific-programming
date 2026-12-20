---
layout: default
title: Code and Statement
kicker: Reproducibility and Academic Integrity
subtitle: Repository details, execution instructions, sources, and AI-use disclosure.
---

## 1. Repository

<div class="panel">
  <p><strong>GitHub repository:</strong> <a href="https://github.com/USERNAME/REPOSITORY" target="_blank" rel="noopener">https://github.com/USERNAME/REPOSITORY</a></p>
  <p><strong>Language and libraries:</strong> Python 3, NumPy, SciPy, pandas, scikit-learn, XGBoost, Matplotlib</p>
</div>

## 2. How to Run It

```bash
git clone https://github.com/USERNAME/REPOSITORY.git
cd REPOSITORY

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The RC charging solver (RK4, forward Euler, analytical check) and the credit-default model comparison (XGBoost, MLP, K-Means) are run from the scripts in the repository.

## 3. Sources and References

1. Yeh, I-C. (2009). *Default of Credit Card Clients* [dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C55S3H>. CC BY 4.0.
2. Yageo RC0603FR-0710KL (10 kΩ resistor) and Murata GRM188R71E105KA12D (1 µF capacitor) datasheets.
3. Chen, T. and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD '16.
4. Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12.
5. Course lecture notes, Weeks 6–12.

## 4. AI-Use Statement

<div class="panel">
  <p><strong>Tools used:</strong> Claude (Anthropic), December 2026.</p>
  <p><strong>Scope of use:</strong> assisting with the site structure, page layout and the wording of the page text from my own results, and regenerating the RC charging figure.</p>
  <p><strong>Verification and authorship:</strong> <em>[Add in your own words how you checked the equations, code and results.]</em></p>
</div>
