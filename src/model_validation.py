import os
import pandas as pd
from data_construction import BASE_PATH

path = os.path.join(BASE_PATH, "nn_data", "window_sweep_results.csv")
df = pd.read_csv(path).sort_values("val_loss_mean")
print(df.head(10).to_string(index=False))