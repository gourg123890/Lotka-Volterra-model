import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.fft import fft, fftfreq

t = np.linspace(0, 200, 3000)



F0 = 10      # fish
R0 = 8       # rabbits
B0 = 2       # bears

y0 = [F0, R0, B0]

alphaF = 1.0
alphaR = 0.8

betaF = 0.05
betaR = 0.03

gamma = 0.15
delta = 0.45

KF = 150
KR = 100


# seasonal cycles (sinus)

season_F = 0.25*np.sin(2*np.pi*t/12)
season_R = 0.20*np.sin(2*np.pi*t/10)


# environmnetal noise


np.random.seed(1)

noise_F = np.cumsum(
    np.random.normal(0,0.001,len(t))
)

noise_R = np.cumsum(
    np.random.normal(0,0.001,len(t))
)

# shocks


shock = np.ones(len(t))

shock_times = [500, 1200, 2000]

for s in shock_times:
    shock[s:s+100] *= 0.6

 
# TIME-VARYING GROWTH RATES


alphaF_t = alphaF*(1 + season_F + noise_F)*shock
alphaR_t = alphaR*(1 + season_R + noise_R)*shock

alphaF_t = np.maximum(alphaF_t,0.05)
alphaR_t = np.maximum(alphaR_t,0.05)


# model

def ecosystem(y,t,params):

    F,R,B = y

    alphaF_t, alphaR_t, tgrid = params

    aF = np.interp(t,tgrid,alphaF_t)
    aR = np.interp(t,tgrid,alphaR_t)

    dFdt = aF*F*(1 - F/KF) - betaF*F*B

    dRdt = aR*R*(1 - R/KR) - betaR*R*B

    dBdt = gamma*(betaF*F*B + betaR*R*B) - delta*B

    return [dFdt,dRdt,dBdt]

params = [alphaF_t,alphaR_t,t]


# solve and plots


sol = odeint(ecosystem,y0,t,args=(params,))

F = sol[:,0]
R = sol[:,1]
B = sol[:,2]


plt.figure(figsize=(10,6))

plt.plot(t,F,label="Fish")
plt.plot(t,R,label="Rabbits")
plt.plot(t,B,label="Bears")

plt.xlabel("Time")
plt.ylabel("Population")
plt.title("Ecosystem with Seasons, Noise, Shocks and Two Prey Species")
plt.legend()
plt.grid()
plt.show()

#fish bear pd
plt.figure(figsize=(6,6))
plt.plot(F,B)
plt.xlabel("Fish")
plt.ylabel("Bears")
plt.title("Fish-Bear Phase Space")
plt.grid()
plt.show()

#rabbit bear ps
plt.figure(figsize=(6,6))

plt.plot(R,B)
plt.xlabel("Rabbits")
plt.ylabel("Bears")
plt.title("Rabbit-Bear Phase Space")
plt.grid()
plt.show()


#3d

from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

ax.plot(R,F,t,lw=1)

ax.set_xlabel("Fish")
ax.set_ylabel("Bears")
ax.set_zlabel("time")
plt.title("3-Species Ecosystem")
plt.show()



'''Fourier analysis'''
# Extract sampling constraints
N = len(t)                  # Total number of data samples (3000)
dt = t[1] - t[0]            # Time step delta

# subtrac  mean 
B_detrended = B - np.mean(B)

# (FFT)
B_fft = fft(B_detrended)
frequencies = fftfreq(N, d=dt)

# Filter out the negative frequencies (FFT outputs symmetric arrays)
half_N = N // 2
positive_frequencies = frequencies[:half_N]

# Compute true amplitude tracking
fft_amplitude = np.abs(B_fft[:half_N]) * (2.0 / N)

# Plotting the Frequency Spectrum
plt.figure(figsize=(10, 5))
plt.plot(positive_frequencies, fft_amplitude, color='darkviolet', lw=2)

# Highlight expected seasonal drivers
# Frequency = 1 / Period
plt.axvline(x=1/12, color='blue', linestyle='--', alpha=0.7, label='Fish Season Cycle (1/12 ≈ 0.083)')
plt.axvline(x=1/10, color='orange', linestyle='--', alpha=0.7, label='Rabbit Season Cycle (1/10 = 0.1)')

plt.title("Frequency Domain Analysis (FFT) of Bear Population")
plt.xlabel("Frequency (Cycles per Unit Time)")
plt.ylabel("Amplitude")
plt.xlim(0, 0.4) 
plt.grid(True, linestyle=":")
plt.legend()
plt.show()