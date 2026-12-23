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

A series RC circuit with a 5 V source (V<sub>s</sub>), a 10 kΩ resistor (R), and a 1 µF capacitor (C) has a time constant τ = RC = 10 ms. Starting from Kirchhoff's Voltage Law, it is modeled by the first-order ordinary differential equation dV<sub>c</sub>/dt = (V<sub>s</sub> - V<sub>c</sub>) / (RC), with V<sub>c</sub>(0) = 0 V. The capacitor voltages at 5, 10, 20, and 40 ms, alongside the 95% rise time, are solved using two numerical methods: fourth-order Runge-Kutta (RK4) with a 1 ms step and Explicit Euler with a 0.5 ms step. RK4 gives 1.96735 V, 3.16060 V, 4.32332 V, and 4.90842 V and t<sub>95</sub> ≈ 0.02996 s, staying within 2 · 10<sup>-6</sup> V of the analytical solution at all four times, whereas Explicit Euler is off by up to ~0.047 V. Step halving and the closed-form analytical solution serve as independent checks.

</div>

<div class="abstract" markdown="1">

### Data and Models: Default of Credit Card Clients

Using the UCI "Default of Credit Card Clients" dataset—30,000 clients, 23 features, and a binary target for whether a client defaults next month—XGBoost (Gradient Boosting) and a Neural Network are compared against each other and a dummy baseline that always predicts no default. Because about 22% of clients default, accuracy alone is misleading. Each model is built as a pipeline (preprocessing plus model) so preprocessing is refitted inside every cross-validation fold with no leakage, split 80/20 with random seed 66 (24,000 training, 6,000 test), and tuned with random search and 3-fold cross-validation scored by ROC AUC. On the held-out test set, the dummy scores 0.7788 accuracy and 0.4378 Macro F1. XGBoost reaches 0.8117 accuracy, 0.7065 Macro F1, and 0.7811 ROC AUC, while the Neural Network has a slightly higher accuracy at 0.8155 but a lower Macro F1 of 0.6760 and ROC AUC of 0.7637, taking about 8 times longer to tune and train. Because of this, XGBoost is chosen. The most recent repayment status is the dominant feature for both models. K-Means clustering with two clusters finds compact groups (silhouette 0.3482) that do not match the default labels (ARI −0.0093, NMI 0.0003), showing that compact geometry is not the same as accurate prediction.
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
