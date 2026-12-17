#%%
import os
import pickle
import tempfile
import time

import requests

API_USER_AGENT = "PesapalloDataAnalysis/1.0"
PESISTULOKSET_HEADERS = {"User-Agent": API_USER_AGENT, "Accept": "application/json"}
FMI_XML_HEADERS = {"User-Agent": API_USER_AGENT, "Accept": "application/xml, text/xml"}


def get_with_retry(*args, **kwargs):
    """Retry a non-200 GET twice, with 30 seconds between attempts."""
    for attempt in range(1, 4):
        response = requests.get(*args, **kwargs)
        status = response.status_code
        if status == 200:
            if attempt > 1:
                print(f"API request succeeded (HTTP 200, attempt {attempt}/3).", flush=True)
            return response
        if attempt == 3:
            print(f"API request failed (HTTP {status}, attempt 3/3).", flush=True)
            return response
        response.close()
        print(f"API request returned HTTP {status} (attempt {attempt}/3). Retrying in 30 seconds.", flush=True)
        time.sleep(30)


def save_to_pickle(data, folder_name, file_name):
    """Save data to a pickle file in a specific subfolder of 'Pesapallo/data'."""
    script_directory = os.path.dirname(os.path.abspath(__file__))
    save_directory = os.path.join(os.path.dirname(script_directory), "data", folder_name)
    os.makedirs(save_directory, exist_ok=True)

    file_path = os.path.join(save_directory, file_name)

    temp_path = None
    try:
        # Keep the temporary file on the same filesystem for atomic replacement.
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=save_directory, prefix=f".{file_name}.",
            suffix=".tmp", delete=False,
        ) as out_file:
            temp_path = out_file.name
            pickle.dump(data, out_file)
            out_file.flush()
            os.fsync(out_file.fileno())
        os.replace(temp_path, file_path)
    finally:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass
# %%
