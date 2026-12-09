import numpy as np
import os
import matplotlib.pyplot as plt

def solve_euler(func, t0, y0, t_end, step_size):
    step_number = int(round((t_end - t0) / step_size))
    time = np.linspace(t0, t_end, step_number + 1)
    y = np.zeros(step_number + 1)
    y[0] = y0
    for i in range(0, step_number):
        y[i + 1] = y[i] + step_size * func(time[i], y[i])

    return time, y

def solve_rk4(func, t0, y0, t_end, step_size):
    step_number = int(round((t_end - t0) / step_size))
    time = np.linspace(t0, t_end, step_number + 1)
    y = np.zeros(step_number + 1)
    y[0] = y0
    for i in range(0, step_number):
        k1 = func(time[i], y[i])
        k2 = func(time[i] + 0.5 * step_size, y[i] + 0.5 * step_size * k1)
        k3 = func(time[i] + 0.5 * step_size, y[i] + 0.5 * step_size * k2)
        k4 = func(time[i] + step_size, y[i] + step_size * k3)
        y[i + 1] = y[i] + (step_size / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    
    return time, y

def differential_equation(_time, capacitor_voltage, source_voltage, resistance, capacitance):
    return (source_voltage - capacitor_voltage) / (resistance * capacitance)

def extract_metrics(times, voltages, target_times, target_voltage, step_size):
    extracted_voltages = []
    for target in target_times:
        index = int(round(target / step_size))
        extracted_voltages.append(voltages[index])

    cross_index = np.argmax(voltages >= target_voltage)
    time1, time2 = times[cross_index - 1], times[cross_index]
    voltage1, voltage2 = voltages[cross_index - 1], voltages[cross_index]
    time_95 = time1 + (target_voltage - voltage1) * (time2 - time1) / (voltage2 - voltage1)
    return extracted_voltages, time_95

def exact_solution_voltage(time, source_voltage, resistance, capacitance, initial_capacitor_voltage):
    if time < 0:
        return initial_capacitor_voltage

    tau = resistance * capacitance

    return source_voltage + (initial_capacitor_voltage - source_voltage) * np.exp(-time / tau)

def exact_solution_time(target_vc, source_voltage, resistance, capacitance, initial_capacitor_voltage):
    tau = resistance * capacitance

    if target_vc == initial_capacitor_voltage:
        return 0.0
    
    ratio = (source_voltage - target_vc) / (source_voltage - initial_capacitor_voltage)
    
    if ratio <= 0:
        raise ValueError(
            "Target Voltage Can't Be Achieved."
        )

    return -tau * np.log(ratio)

# Problem Parameters
source_voltage = 5.0
resistance = 10000.0
capacitance = 1.0e-6
initial_capacitor_voltage = 0
tau = resistance * capacitance

target_times = [0.005, 0.010, 0.020, 0.040]
target_voltage = 0.95 * source_voltage

t_end = 0.040
euler_step_size = 0.0005
rk4_step_size = 0.0010

ode_func = lambda t, vc: differential_equation(t, vc, source_voltage, resistance, capacitance)

t_euler, v_euler = solve_euler(ode_func, 0.0, initial_capacitor_voltage, t_end, euler_step_size)
t_rk4, v_rk4 = solve_rk4(ode_func, 0.0, initial_capacitor_voltage, t_end, rk4_step_size)

euler_voltages, euler_t95 = extract_metrics(t_euler, v_euler, target_times, target_voltage, euler_step_size)
rk4_voltages, rk4_t95 = extract_metrics(t_rk4, v_rk4, target_times, target_voltage, rk4_step_size)

exact_voltages = [
            exact_solution_voltage(target_times[0], source_voltage, resistance, capacitance, initial_capacitor_voltage),
            exact_solution_voltage(target_times[1], source_voltage, resistance, capacitance, initial_capacitor_voltage),
            exact_solution_voltage(target_times[2], source_voltage, resistance, capacitance, initial_capacitor_voltage),
            exact_solution_voltage(target_times[3], source_voltage, resistance, capacitance, initial_capacitor_voltage),
        ]
exact_t95 = exact_solution_time(0.95 * source_voltage, source_voltage, resistance, capacitance, initial_capacitor_voltage)

print("## Euler Voltages and Euler t95 ##")
print("t = 0.005 : V =", euler_voltages[0], "| Error =", abs(euler_voltages[0] - exact_voltages[0]))
print("t = 0.010 : V =", euler_voltages[1], "| Error =", abs(euler_voltages[1] - exact_voltages[1]))
print("t = 0.020 : V =", euler_voltages[2], "| Error =", abs(euler_voltages[2] - exact_voltages[2]))
print("t = 0.040 : V =", euler_voltages[3], "| Error =", abs(euler_voltages[3] - exact_voltages[3]))
print("V = 0.95 * Source Voltage : T =", euler_t95, "| Error =", abs(euler_t95 - exact_t95))

print("## RK4 Voltages and RK4 t95 ##")
print("t = 0.005 : V =", rk4_voltages[0], "| Error =", abs(rk4_voltages[0] - exact_voltages[0]))
print("t = 0.010 : V =", rk4_voltages[1], "| Error =", abs(rk4_voltages[1] - exact_voltages[1]))
print("t = 0.020 : V =", rk4_voltages[2], "| Error =", abs(rk4_voltages[2] - exact_voltages[2]))
print("t = 0.040 : V =", rk4_voltages[3], "| Error =", abs(rk4_voltages[3] - exact_voltages[3]))
print("V = 0.95 * Source Voltage : T =", rk4_t95, "| Error =", abs(rk4_t95 - exact_t95))

print("## Exact Solutions ##")
print("t = 0.005 : V =", exact_voltages[0])
print("t = 0.010 : V =", exact_voltages[1])
print("t = 0.020 : V =", exact_voltages[2])
print("t = 0.040 : V =", exact_voltages[3])
print("V = 0.95 * Source Voltage : T =", exact_t95)

t_exact = np.linspace(0.0, t_end, 400)
v_exact_curve = [
    exact_solution_voltage(t, source_voltage, resistance, capacitance, initial_capacitor_voltage)
    for t in t_exact
]

os.makedirs("assets/figures", exist_ok=True)

plt.figure(figsize=(8, 4.8), dpi=150)
plt.plot(t_exact, v_exact_curve, "k-", linewidth=2.0, label="Exact Analytical")
plt.plot(t_rk4, v_rk4, "o", markersize=4, color="#1f77b4", label=f"RK4 (h = {rk4_step_size} s)")
plt.plot(t_euler, v_euler, "--", linewidth=1.4, color="#d62728", label=f"Forward Euler (h = {euler_step_size} s)")

plt.axhline(target_voltage, color="gray", linestyle=":", linewidth=1.0, label=f"95% Target ({target_voltage:.2f} V)")
plt.plot(rk4_t95, target_voltage, "s", markersize=6, color="#2ca02c", label=f"t_95 = {rk4_t95:.5f} s (RK4)")

plt.title("RC Circuit Charging Response (R = 10 kΩ, C = 1.0 µF, Vs = 5.0 V)")
plt.xlabel("Time t (s)")
plt.ylabel("Capacitor Voltage V_c (V)")
plt.xlim(0, t_end)
plt.ylim(0, 5.3)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("assets/figures/numerical-result.png")
plt.close()

