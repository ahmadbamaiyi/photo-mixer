import os
from itertools import combinations

# Modalities
modalities = ["A", "B", "C"]

# Root directory
root = "Multimodal_Dataset"

# Create root folder
os.makedirs(root, exist_ok=True)

# Create folders for every subset
for r in range(len(modalities) + 1):
    for subset in combinations(modalities, r):

        # Name the folder
        if len(subset) == 0:
            break
        else:
            folder_name = "_".join(subset)

        folder_path = os.path.join(root, folder_name)
        os.makedirs(folder_path, exist_ok=True)

print("Folders created successfully!")