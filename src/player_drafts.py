#%%
import pandas as pd
import pickle
#%%
# Read Excel file
file_path = r'c:\Users\Marku\Documents\Yliopisto\Ohjelmointi\OmatProjektit\Pesapallo\data\Pelaajasiirrot_2022.xlsx'
player_drafts = pd.read_excel(file_path)

# Rename columns
player_drafts.columns = ["last_name", "first_name", "type", "old_team", "new_team", "new_level",
                         "loan_time", "home_team", "start_date", "start_time",
                         "draft_cancelling_date", "draft_cancelling_time",
                         "raised_level", "raised_level_date"]

# Convert start_date to datetime
player_drafts["start_date"] = pd.to_datetime(player_drafts["start_date"], format="%d.%m.%Y")

# Define targets
draft_target = ["Täysseurasiirto – Superpesis, miesten Ykköspesis",
                "Määräaikainen seurasiirto – Superpesis, miesten Ykköspesis"]
level_target = "Miesten Superpesis"

# Filter data
player_drafts_mens_super = player_drafts[
    (player_drafts["type"].isin(draft_target) | (player_drafts["new_level"] == level_target)) &
    (player_drafts["start_date"] >= pd.to_datetime("24.04.2022", format="%d.%m.%Y")) &
    (player_drafts["start_date"] <= pd.to_datetime("16.08.2022", format="%d.%m.%Y"))
]
# %%
file_name = "player_drafts.pickle"
out_file = open(file_name, 'wb')
pickle.dump(player_drafts_mens_super, out_file)
out_file.close()
# %%
