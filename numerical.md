---
layout: default
title: Numerical Problem
kicker: Weeks 11–12
subtitle: RC capacitor charging solved with fourth-order Runge–Kutta (RK4) and Explicit Euler, verified via step-halving and the analytical solution.
math: true
---

## 1. Problem Setup, Model and Governing Equations

A series RC circuit connects a 5 V ideal DC source V<sub>s</sub>, a 10 kΩ resistor R, and an initially uncharged 1 µF capacitor C through an ideal switch closed at t = 0 s. The time constant, calculated as the product of R and C, is 10 ms (0.010 s). It is modeled as an ideal, lumped-element model with constant component values and negligible parasitic inductance, wire resistance, and source resistance.

<div class="equation-box">
\[V_s = R\,C\,\frac{dV_c}{dt} + V_c(t), \qquad V_c(0) = 0\text{ V}\]
\[V_c(t) = V_s\left(1 - e^{-t/(RC)}\right), \qquad t_{95} = -R\,C\ln(0.05)\]
</div>

**Question**: Find the capacitor voltages V<sub>c</sub>(t) at 5, 10, 20, and 40 ms (t = 0.005, 0.010, 0.020, and 0.040 s), alongside the 95% rise time t<sub>95</sub>, which is the time for V<sub>c</sub> to reach 0.95 × V<sub>s</sub> = 4.75 V.


| Symbol | Meaning | Value | Units | Source |
|---|---|---:|---|---|
| V<sub>c</sub>(t) | Unknown: capacitor voltage, V<sub>c</sub>(0) = 0 | 0 ≤ V<sub>c</sub> < 5.0 | V | State variable |
| t<sub>95</sub> | Unknown: time to reach 95% of V<sub>s</sub> | t ≥ 0 | s | Target metric |
| V<sub>s</sub> | Ideal DC supply (step at t = 0) | 5.0 | V | Stated assumption |
| R | Series resistance | 10000 | Ω | Stated Assumption |
| C | Capacitance | 1.0 × 10<sup>−6</sup> | F | Stated Assumption |
| τ = RC | Time constant | 0.010 | s | Derived |

## 2. Equations in Solved Form

<div class="equation-box">
\[\frac{dV_c}{dt} = g_1(t, V_c) = \frac{V_s - V_c}{R\,C} = 500 - 100\,V_c \quad [\text{V/s}], \qquad V_c(0) = 0\text{ V}\]
</div>

Starting with Kirchhoff's Voltage Law (KVL), V<sub>s</sub> = I · R + V<sub>c</sub>, and the capacitor relation I = C · dV<sub>c</sub>/dt, we get a first-order ordinary differential equation: V<sub>s</sub> = RC dV<sub>c</sub>/dt + V<sub>c</sub>. Rearranging shows that the derivative of the capacitor voltage equals the source voltage minus the capacitor voltage, all divided by RC (the time constant): g<sub>1</sub>(t, V<sub>c</sub>) = (V<sub>s</sub> - V<sub>c</sub>) / (RC).

## 3. Numerical Method and Settings

- **Algorithm:** The problem is solved with two numerical methods: fourth-order Runge–Kutta (RK4) and Explicit Euler. The 95% rise time t<sub>95</sub> is found using linear interpolation across the step that crosses 4.75 V.
- **Steps:** Starting from V<sub>c</sub>(0) = 0 V at t<sub>0</sub> = 0 s, RK4 uses a 1 ms step (h = 0.0010 s, 40 steps), while Explicit Euler uses half the step size of RK4 at 0.5 ms (h = 0.0005 s, 80 steps).
- **Final time and stability:** t<sub>end</sub> = 0.040 s, equal to 4τ. Both schemes are explicit, so no iteration tolerance is needed, and both steps are well inside the stability limit h < 2RC = 0.020 s. Because the methods are explicit, there is no convergence criterion; accuracy is evaluated via step halving and the analytical solution.

## 4. Numerical Results

<figure>
  <img src="assets/figures/numerical-result.png" alt="Capacitor voltage versus time for RK4, Explicit Euler, and the analytical solution">
  <figcaption>Figure 1: V<sub>c</sub> (V) versus t (s) from 0 to 0.040 s for RK4 (h = 0.001 s), Explicit Euler (h = 0.0005 s) and the analytical solution. The curve crosses 4.75 V at t<sub>95</sub> ≈ 0.029959 s.</figcaption>
</figure>

**Primary result (RK4, h = 0.0010 s):** V<sub>c</sub>(0.005 s) = 1.96735 V, V<sub>c</sub>(0.010 s) = 3.16060 V, V<sub>c</sub>(0.020 s) = 4.32332 V, V<sub>c</sub>(0.040 s) = 4.90842 V, and t<sub>95</sub> = 0.02996 s.

| t (s) | Analytical (V) | RK4, h = 0.001 s (V) | RK4 error (V) | Explicit Euler, h = 0.0005 s (V) | Explicit Euler error (V) |
|---|---:|---:|---:|---:|---:|
| 0.005 | 1.96735 | 1.96735 | 1.37 × 10<sup>−6</sup> | 2.00632 | 0.03897 |
| 0.010 | 3.16060 | 3.16060 | 1.67 × 10<sup>−6</sup> | 3.20757 | 0.04697 |
| 0.020 | 4.32332 | 4.32332 | 1.23 × 10<sup>−6</sup> | 4.35744 | 0.03412 |
| 0.040 | 4.90842 | 4.90842 | 3.32 × 10<sup>−7</sup> | 4.91742 | 0.00900 |

| Method | h (s) | t<sub>95</sub> (s) | Error vs analytical (s) |
|---|---:|---:|---:|
| Analytical | n/a | 0.029957 | n/a |
| RK4 | 0.0010 | 0.029959 | 2.04 × 10<sup>−6</sup> |
| RK4 | 0.0005 | 0.029958 | 9.71 × 10<sup>−7</sup> |
| Explicit Euler | 0.0005 | 0.029205 | 7.52 × 10<sup>−4</sup> |
| Explicit Euler | 0.00025 | 0.029582 | 3.75 × 10<sup>−4</sup> |

## 5. Independent Check

- **Analytical solution:** Comparing both methods against the analytical solution, RK4 is within about 2 × 10<sup>−6</sup> V at all four times (between 3.3 × 10<sup>−7</sup> V at 0.040 s and 1.7 × 10<sup>−6</sup> V at 0.010 s), while Explicit Euler is off by up to about 0.047 V. For the 95% rise time, the analytical solution gives 0.029957 s, RK4 gives 0.029959 s, and Explicit Euler gives 0.029205 s.
- **Step halving:** Halving the step size cuts Explicit Euler's error at 0.040 s roughly in half (0.00900 V to 0.00454 V), while RK4's error drops much faster (3.3 × 10<sup>−7</sup> V to 2.0 × 10<sup>−8</sup> V). This matches the expected first-order versus fourth-order convergence. However, because the 95% rise time t<sub>95</sub> is found using linear interpolation, the interpolation error dominates against RK4's integration error—causing the t<sub>95</sub> error shown above (2.04 × 10<sup>−6</sup> s to 9.71 × 10<sup>−7</sup> s) to be cut by roughly half instead of the expected factor of 16.

## 6. Interpretation, Claim and Limitation

**Physical meaning:** The capacitor charges exponentially and reaches 95% of the supply after about three time constants (3τ = 30 ms; t<sub>95</sub> = 0.02996 s).

**Claim:** RK4 reproduces the RC charging curve far more accurately than Explicit Euler.

**Evidence:** At t = 0.040 s the error against the analytical solution is 3.3 × 10<sup>−7</sup> V for RK4 (h = 1 ms) versus 0.009 V for Explicit Euler (h = 0.5 ms), and Euler's error reaches about 0.047 V at 0.010 s (Section 4 table).

**Limitation:** The main limitation is that the circuit is modeled as an ideal, lumped-element model with constant component values, meaning that real parasitics, component tolerances, and temperature effects are not modeled.
