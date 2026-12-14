import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint


y0 = [10, 1]  # [fish, bears] in hundreds

t = np.linspace(0, 100, 1000)

alpha = 1.1
beta = 0.4
gamma = 0.1
delta = 0.4

#randomness for alpha nad beta
np.random.seed(1)

# Independent environmental factors
noise_alpha = np.cumsum(np.random.normal(0, 0.002, len(t)))
noise_beta  = np.cumsum(np.random.normal(0, 0.002, len(t)))

alpha_t = alpha * (1 + noise_alpha)
beta_t  = beta  * (1 + noise_beta)

# Prevent negative rates
alpha_t = np.maximum(alpha_t, 0.01)
beta_t  = np.maximum(beta_t, 0.01)



# Original clean solution
params_det = [alpha, beta, delta, gamma]

def sim_det(variables, t, params):
    x, y = variables
    alpha, beta, delta, gamma = params

    dxdt = alpha*x - beta*x*y
    dydt = gamma*x*y - delta*y

    return [dxdt, dydt]

sol_det = odeint(sim_det, y0, t, args=(params_det,))

def sim(variables, t, params):

    x, y = variables

    alpha_t, beta_t, t_grid, gamma, delta = params

    alpha_eff = np.interp(t, t_grid, alpha_t)
    beta_eff  = np.interp(t, t_grid, beta_t)

    dxdt = alpha_eff*x - beta_eff*x*y
    dydt = gamma*x*y - delta*y

    return [dxdt, dydt]

params = [alpha_t, beta_t, t, gamma, delta]


sol = odeint(sim, y0, t, args=(params,))


plt.figure(figsize=(8, 5))

plt.plot(t, sol[:,0], label="Fish", color="b")
plt.plot(t, sol[:,1], label="Bears", color="r")

plt.xlabel("Time")
plt.ylabel("Population (hundreds)")
plt.title("Predator-Prey Dynamics with Environmental Noise")
plt.legend()
plt.grid(True)

plt.show()


# Phase Space

plt.figure(figsize=(6, 6))

plt.plot(sol[:,0], sol[:,1], 'k', lw=1)

plt.plot(sol[0,0], sol[0,1], 'go', label="Start")
plt.plot(sol[-1,0], sol[-1,1], 'ro', label="End")

# Equilibrium o
x_eq = delta / gamma
y_eq = alpha / beta

plt.plot(x_eq, y_eq, 'ms', markersize=5, label="Equilibrium")

plt.xlabel("Fish (hundreds)")
plt.ylabel("Bears (hundreds)")
plt.title("Phase Space with Noise in α and β")
plt.legend()
plt.grid(True)

plt.show()

#  fluctuating parameters

plt.figure(figsize=(8, 5))

plt.plot(t, alpha_t, label=r'$\alpha(t)$')
plt.plot(t, beta_t, label=r'$\beta(t)$')

plt.xlabel("Time")
plt.ylabel("Parameter Value")
plt.title("Environmental Variation")
plt.legend()
plt.grid(True)

plt.show()


#compare 
plt.figure(figsize=(8,5))

plt.plot(t, sol_det[:,0], 'b--', label='Fish (deterministic)')
plt.plot(t, sol[:,0], 'b', label='Fish (noisy)')

plt.plot(t, sol_det[:,1], 'r--', label='Bears (deterministic)')
plt.plot(t, sol[:,1], 'r', label='Bears (noisy)')

plt.xlabel("Time")
plt.ylabel("Population (hundreds)")
plt.title("Deterministic vs Noisy Dynamics")
plt.legend()
plt.grid(True)

plt.show()