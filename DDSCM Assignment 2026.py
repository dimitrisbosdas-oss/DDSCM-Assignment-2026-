import pandas as pd
import matplotlib.pyplot as plt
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