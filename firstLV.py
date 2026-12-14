import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint


y0 = [10,1] # [fish, bears] units in hundreds

t = np.linspace(0,50,num=1000)

alpha = 1.1
beta = 0.4
delta = 0.1
gamma = 0.4

# steady state initial conditions
# y0 = [gamma/delta , alpha/beta] # [fish, bears] units in hundreds


params = [alpha, beta, delta, gamma]

def sim(variables, t, params):

    # fish population level
    x = variables[0]

    # bear population level
    y = variables[1]


    alpha = params[0]
    beta = params[1]
    delta = params[2]
    gamma = params[3]

    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y

    return([dxdt, dydt])


y = odeint(sim, y0, t, args=(params,))

#plot of population vs time

fig, ax = plt.subplots()

ax.plot(t, y[:,0], color="b", label="Fish")
ax.plot(t, y[:,1], color="r", label="Bears")

ax.set_ylabel("Population (hundreds)")
ax.set_xlabel("Time")
plt.xlim(-0.5,50.5)
ax.legend()

plt.show()

#phase space plot with eq. point

plt.figure(figsize=(6,5))

plt.plot(y[:,0], y[:,1], 'k')
plt.plot(y[0,0], y[0,1], 'go', label='Start')
plt.plot(y[-1,0], y[-1,1], 'ro', label='End')
plt.plot(4, 2.75, 'ms', markersize=5, label='Equilibrium')
plt.xlabel("Fish (hundreds)")
plt.ylabel("Bears (hundreds)")
plt.title("Phase Space Plot")
plt.legend()
plt.grid(True)

plt.show()

#phase space plot for different IC
initial_conditions = [
    [10, 1],
    [8, 2],
    [6, 4],
    [12, 3],
    [4, 1]
]

plt.figure(figsize=(7, 6))

for y0 in initial_conditions:
    y = odeint(sim, y0, t, args=(params,))
    plt.plot(y[:,0], y[:,1], label=f'y0={y0}')

plt.xlabel("Fish (hundreds)")
plt.ylabel("Bears (hundreds)")
plt.title("Phase Space for Different Initial Conditions")
plt.legend()
plt.grid(True)

plt.show()


from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

ax.plot(y[:,0], y[:,1], t)

ax.set_xlabel("Fish")
ax.set_ylabel("Bears")
ax.set_zlabel("Time")

plt.show()