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

weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
weekday_avg = np.zeros(7)

for k in range(7):
    weekday_avg[k] = D[k::7].mean()
    print(weekday_names[k], "average =", round(weekday_avg[k], 3))

plt.figure(figsize=(7, 4))
plt.bar(weekday_names, weekday_avg)
plt.xlabel("Day of the week")
plt.ylabel("Average demand")
plt.title("Average demand per weekday 2014-2016")
plt.show()

#a3) Share of zero-demand days in 2014-2016
d_total  = len(D)
d_zero   = np.sum(D == 0)
share    = d_zero / d_total

print("a3) Total days:", d_total)
print("Zero-demand days:", d_zero)
print("Share of zero-demand days:", round(share * 100, 1), "%")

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
    
