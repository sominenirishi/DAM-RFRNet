import os
import requests
from tqdm import tqdm

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

SAVE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'clear_images'))
ensure_dir(SAVE_DIR)

NUM_IMAGES = 500
IMAGE_SIZE = 1024  # picsum returns square

for i in tqdm(range(1, NUM_IMAGES + 1), desc="Downloading clear images"):
    url = f"https://picsum.photos/{IMAGE_SIZE}"
    resp = requests.get(url, timeout=10)
    if resp.status_code == 200:
        img_path = os.path.join(SAVE_DIR, f"clear_{i:03d}.jpg")
        with open(img_path, 'wb') as f:
            f.write(resp.content)
    else:
        tqdm.write(f"Failed to fetch image {i}, status {resp.status_code}")

print(f"Downloaded {NUM_IMAGES} images to {SAVE_DIR}")
