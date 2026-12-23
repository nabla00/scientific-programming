---
layout: default
title: Main
kicker: Izmir Katip Celebi University · Electrical-Electronics Engineering Department
heading: EEE213 · Scientific Programming
subtitle: 3rd Term · 2026-2027 Fall — Course project and portfolio site.
---

## Student Information

<div class="info-grid">
  <div class="info-item"><span class="info-label">Name</span><span>Beraat Durmaz</span></div>
  <div class="info-item"><span class="info-label">Student ID</span><span>250403034</span></div>
  <div class="info-item"><span class="info-label">Department</span><span>Electrical-Electronics Engineering</span></div>
  <div class="info-item"><span class="info-label">University</span><span>Izmir Katip Celebi University</span></div>
  <div class="info-item"><span class="info-label">Course</span><span>EEE213 · Scientific Programming</span></div>
  <div class="info-item"><span class="info-label">Contact</span><span><a href="mailto:250403034@ogr.ikc.edu.tr">250403034@ogr.ikc.edu.tr</a></span></div>
</div>

## Abstracts

<div class="abstract" markdown="1">

### Numerical Problem: RC Capacitor Charging

A series RC circuit with values R = 10 kΩ, C = 1 µF, V<sub>s</sub> = 5V, is modelled by the first order ODE dV<sub>c</sub>/dt = (V<sub>s</sub> - V<sub>c</sub>) / (RC), with V<sub>c</sub>(0) = 0 V. The capacitor voltage at 5, 10, 20 and 40 ms, and the 95% rise time are computed with fourth order Runge-Kutta (RK4) and compared with Explicit Euler. RK4 gives 1.96735V, 3.16060 V, 4.32332 V, and 4.90842 V and t<sub>95</sub> ≈ 0.02996 s, agreeing with the analytical solution to within 2 · 10<sup>-6</sup> V at all four times, whereas Explicit Euler is off by up to ~0.047V. Step halving and the closed form solution serve as independent checks.

</div>

<div class="abstract" markdown="1">

### Data and Models: Default of Credit Card Clients

Using the UCI, "Default of Credit Card Clients" dataset, with 30,000 clients and a binary default target, XGBoost and Neural Network machine learning models are compared. Both XGBoost and Neural Network methods are tuned by cross validated, random search inside a preprocessing pipeline, and are compared against a majority class dummy baseline and one another. On a held-out test set, the dummy scores 0.7788 accuracy and 0.4378 Macro F1. XGBoost reaches 0.8117 accuracy, 0.7065 Macro F1, and 0.7811 ROC AUC, while the Neural Network has marginally higher accuracy at 0.8155 but a lower Macro F1 of 0.6760 and ROC AUC of 0.7637 while taking about 8 times longer to tune and train. The most recent repayment status is the dominant feature for both models. K-Means clustering with two clusters finds compact groups with a silhouette of 0.3482, that do not line up with the default labels with an ARI of -0.0093 and an NMI of 0.0003.
</div>

## Site Pages

<div class="card-grid">
  <a class="nav-card" href="{{ '/numerical.html' | relative_url }}">
    <span class="nav-card-num">01 / NUMERICAL PROBLEM</span>
    <h3>Numerical Problem</h3>
    <p>RC charging solved with RK4 and Explicit Euler, verified against the analytical solution.</p>
  </a>
  <a class="nav-card" href="{{ '/model.html' | relative_url }}">
    <span class="nav-card-num">02 / DATA AND MODEL</span>
    <h3>Data and Model</h3>
    <p>XGBoost, Neural Network and K-Means on the Default of Credit Card Clients dataset.</p>
  </a>
  <a class="nav-card" href="{{ '/presentation.html' | relative_url }}">
    <span class="nav-card-num">03 / SLIDES</span>
    <h3>Presentation</h3>
    <p>Week 10 slides, viewable inline or downloadable as PDF.</p>
  </a>
  <a class="nav-card" href="{{ '/code.html' | relative_url }}">
    <span class="nav-card-num">04 / REPRODUCIBILITY</span>
    <h3>Code and Statement</h3>
    <p>Repository, how to run the code, sources and AI use statement.</p>
  </a>
</div>
