import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
# a)
flm_1 = pd.read_csv("Data2014-2016DemandWeather.csv")
#flnm_2 = pd.read_csv("Data2014-2016DemandWeather.csv")

D = flm_1["D_demand"].to_numpy()    # storing the demands in a numpy array 𝐷
plt.plot(D)                         # plotting the demand
plt.xlabel("Demand")
plt.ylabel("Date")
plt.show()

for i in range(0, len(D), 7):      # Computing the average demand per weekday
    d_w = D[i:i+7]
    print(d_w)

plt.plot(d_w)
plt.xlabel("Demand")
plt.ylabel("Week")
plt.show()

#Seasonal rend.

# b)
# 1) generate mean demand forecast 𝐷̂𝑡, using historic demands 𝐷0, 𝐷1, ... , 𝐷𝑡−1 
d_MA = []  # Moving Average n = 4
for t in range(4, len(D)):
    d_w = D[t-4:t]
    avg = float(np.mean(d_w))
    d_MA.append(avg)
    
print(d_MA)

# 2) Exponential smoothing
a = 2 / (4 + 1)
d_MA_ES = [float(np.mean(D[:4]))]
for t in range(4, len(D)):
    F = float(a * D[t-1] + (1 - a) * d_MA_ES[-1])
    d_MA_ES.append(F)
print(d_MA_ES)

# 3. MA_Wkd(n = 4): Moving average on the past 4 same weekdays
d_MA_Wkd = []
for t in range(28, len(D)):
  avg_wkd = float(np.mean(D[t - 28 : t : 7]))
  d_MA_Wkd.append(avg_wkd)
print(d_MA_Wkd)
    
