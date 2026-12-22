---
layout: default
title: Numerical Problem
kicker: Weeks 11–12
subtitle: RC capacitor charging solved with fourth-order Runge–Kutta (RK4) and forward Euler, verified via step-halving and the analytical solution.
math: true
---

## 1. Problem Setup, Model and Governing Equations

A series RC circuit has an ideal DC source V<sub>s</sub>, a linear resistor R and an initially uncharged capacitor C, connected through an ideal switch closed at t = 0 s. A lumped-element model is assumed: negligible parasitic inductance, wire resistance and source resistance, and constant component values.

<div class="equation-box">
\[V_s = R\,C\,\frac{dv_C}{dt} + v_C(t), \qquad v_C(0) = 0\text{ V}\]
\[v_C(t) = V_s\left(1 - e^{-t/(RC)}\right), \qquad t_{95} = -R\,C\ln(0.05)\]
</div>

**The question:** compute v<sub>C</sub>(t) at t = 0.005, 0.010, 0.020 and 0.040 s, and the 95% rise time t<sub>95</sub>, i.e. the time for v<sub>C</sub> to reach 0.95 V<sub>s</sub> = 4.75 V.

| Symbol | Meaning | Value | Units | Source |
|---|---|---:|---|---|
| v<sub>C</sub>(t) | Unknown: capacitor voltage, v<sub>C</sub>(0) = 0 | 0 ≤ v<sub>C</sub> < 5.0 | V | State variable |
| t<sub>95</sub> | Unknown: time to reach 95% of V<sub>s</sub> | t ≥ 0 | s | Target metric |
| V<sub>s</sub> | Ideal DC supply (step at t = 0) | 5.0 | V | Stated assumption |
| R | Series resistance | 10000 | Ω | Yageo RC0603FR-0710KL datasheet |
| C | Capacitance | 1.0 × 10<sup>−6</sup> | F | Murata GRM188R71E105KA12D datasheet |
| τ = RC | Time constant | 0.010 | s | Derived |

## 2. Equations in Solved Form

<div class="equation-box">
\[\frac{dv_C}{dt} = g_1(t, v_C) = \frac{V_s - v_C}{R\,C} = 500 - 100\,v_C \quad [\text{V/s}], \qquad v_C(0) = 0\text{ V}\]
</div>

Starting from Kirchhoff's voltage law V<sub>s</sub> = I·R + v<sub>C</sub> and the capacitor relation I = C·dv<sub>C</sub>/dt, substitution gives V<sub>s</sub> = RC·dv<sub>C</sub>/dt + v<sub>C</sub>. Subtracting v<sub>C</sub> and dividing by RC isolates the rate function g<sub>1</sub>(t, v<sub>C</sub>) = (V<sub>s</sub> − v<sub>C</sub>)/(RC).

## 3. Numerical Method and Settings

- **Algorithm:** explicit fourth-order Runge–Kutta (RK4), benchmarked against forward Euler. t<sub>95</sub> is extracted by linear interpolation across the step that crosses 4.75 V.
- **Steps:** v<sub>C</sub>(0) = 0 V at t<sub>0</sub> = 0 s. RK4 uses h = 0.0010 s (40 steps); forward Euler uses h = 0.0005 s (80 steps).
- **Final time and stability:** t<sub>end</sub> = 0.040 s (4τ). Both schemes are explicit, so no iteration tolerance is needed, and both steps are well inside the stability limit h < 2RC = 0.020 s. Because the methods are explicit, there is no convergence criterion; accuracy is judged by step halving and the analytical solution (Section 5).

## 4. Numerical Results

<figure>
  <img src="assets/figures/numerical-result.png" alt="Capacitor voltage versus time for RK4, Forward Euler, and the analytical solution">
  <figcaption>Figure 1: v<sub>C</sub> (V) versus t (s) from 0 to 0.040 s for RK4 (h = 0.001 s), forward Euler (h = 0.0005 s) and the analytical solution. The curve crosses 4.75 V at t<sub>95</sub> ≈ 0.029959 s.</figcaption>
</figure>

**Primary result (RK4, h = 0.0010 s):** v<sub>C</sub>(0.005 s) = 1.96735 V, v<sub>C</sub>(0.010 s) = 3.16060 V, v<sub>C</sub>(0.020 s) = 4.32332 V, v<sub>C</sub>(0.040 s) = 4.90842 V, and t<sub>95</sub> = 0.02996 s.

| t (s) | Analytical (V) | RK4, h = 0.001 s (V) | Forward Euler, h = 0.0005 s (V) | Euler error (V) |
|---|---:|---:|---:|---:|
| 0.005 | 1.96735 | 1.96735 | 2.00632 | 0.03897 |
| 0.010 | 3.16060 | 3.16060 | 3.20757 | 0.04697 |
| 0.020 | 4.32332 | 4.32332 | 4.35744 | 0.03412 |
| 0.040 | 4.90842 | 4.90842 | 4.91742 | 0.00900 |

| Method | h (s) | t<sub>95</sub> (s) |
|---|---:|---:|
| Analytical | n/a | 0.029957 |
| RK4 | 0.0010 | 0.029959 |
| RK4 | 0.0005 | 0.029958 |
| Forward Euler | 0.0005 | 0.029205 |
| Forward Euler | 0.00025 | 0.029582 |

## 5. Independent Check

- **Analytical solution:** the exact values above agree with RK4 to five decimals. The RK4 error is between 3.3 × 10<sup>−7</sup> V (at 0.040 s) and 1.7 × 10<sup>−6</sup> V (at 0.010 s) at the four times, and t<sub>95</sub> = 0.029957 s versus 0.029959 s from RK4. The small difference comes from the linear interpolation, not the integrator.
- **Step halving:** halving the Euler step from 0.0005 s to 0.00025 s roughly halves the error at 0.040 s (0.00900 V to 0.00454 V), confirming first-order convergence. Halving the RK4 step drops that error from 3.3 × 10<sup>−7</sup> V to 2.0 × 10<sup>−8</sup> V, consistent with fourth-order convergence.

## 6. Interpretation, Claim and Limitation

**Physical meaning:** the capacitor charges exponentially and reaches 95% of the supply after about three time constants (3τ = 30 ms; t₉₅ = 0.02996 s).

**Claim:** RK4 reproduces the RC charging curve far more accurately than forward Euler.

**Evidence:** at t = 0.040 s the error against the analytical solution is 3.3 × 10<sup>−7</sup> V for RK4 (h = 1 ms) versus 0.009 V for forward Euler (h = 0.5 ms), and Euler's error reaches about 0.047 V at 0.010 s (Section 4 table).

**Limitation:** the model is an idealised lumped circuit with constant R and C and an ideal source, so real parasitics, component tolerances and temperature effects are not modelled.
