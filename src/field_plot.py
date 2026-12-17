#%%
import matplotlib.pyplot as plt
from matplotlib.pyplot import figure
from matplotlib.patches import Wedge
import numpy as np
import pickle
import pandas as pd

#%%

# TODO clarify the input...
def display_pesapallo_field(points):
    plt.clf()  # Clear the current figure
    x_coord = points['x']
    # Scale x values between 0-42
    x_coord = (x_coord - min(x_coord)) / (max(x_coord) - min(x_coord)) * (42) 
    y_coord = points['y']

    plt.figure(figsize=(3, 5))
    plt.plot([0,42],[0,0],ls='-',lw=1,c="black")   
    plt.plot([0,0],[0,64],ls='-',lw=1,c="black")   
    plt.plot([42,42],[0,64],ls='-',lw=1,c="black")

    plt.plot([21,0],[96,64],ls='-',lw=1,c="black")
    plt.plot([21,42],[96,64],ls='-',lw=1,c="black")
    plt.plot([3,39],[57.5,57.5],ls='-',lw=1,c="black")
    plt.plot([2.5,31.5],[59,80],ls='-',lw=1,c="black")
    plt.plot([21,35],[57.5,57.5],ls='-',lw=1,c="black")

    a = 3  # diameter
    b = 3
    x_0 = 57.5
    y_0 = 0
    x = np.linspace(-a + x_0, a + x_0)
    y = b * np.sqrt(1 - ((x - x_0) / a) ** 2) + y_0
    plt.plot(y, x, c="black")

    a = 3  # diameter
    b = 3
    x_0 = 57.5
    y_0 = 42
    x = np.linspace(-a + x_0, a + x_0)
    y = - b * np.sqrt(1 - ((x - x_0) / a) ** 2) + y_0
    plt.plot(y, x, c="black")

    plt.scatter(x_coord, y_coord)

    plt.show()

#%%

  

#%%
# Example usage:
# Assuming 'data_points' is a NumPy array with hit coordinates
#file_name = 'hit_evaluation.pickle'
#with open(file_name, 'rb') as f:
#    hits = pickle.load(f)
#its = pd.DataFrame(hits, columns=['player','home','away','base','turn','x','y','evaluation'])

#%%
#hit_limits = hits[(hits.loc[:,'player'] == 7723) & (hits.loc[:,'evaluation'] > 0)]
#display_pesapallo_field(hit_limits.loc[:,['x','y']].to_numpy(float))
#hit_limits = hits[(hits.loc[:,'player'] == 7723) & (hits.loc[:,'evaluation'] < 0)]
#display_pesapallo_field(hit_limits.loc[:,['x','y']].to_numpy(float))
# %%

# %%
