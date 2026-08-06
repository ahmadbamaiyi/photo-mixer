import cv2
import os

folder_a = "C:\\Users\\AHMAD'S PC\\Desktop\\dataset\\A"
folder_b = "C:\\Users\\AHMAD'S PC\\Desktop\\dataset\\B"
folder_h = "C:\\Users\\AHMAD'S PC\\Desktop\\dataset\\H"

images = []


for file in os.listdir(folder_a):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        img = cv2.imread(os.path.join(folder_a, file))
        images.append(img)
for file in os.listdir(folder_b):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        img = cv2.imread(os.path.join(folder_b, file))
        images.append(img)

for file in os.listdir(folder_h):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        img = cv2.imread(os.path.join(folder_h, file))
        images.append(img)


print(f"Loaded {len(images)} images.")
print(f"Loaded {len(images)} images.")