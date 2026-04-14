import os
import cv2
import matplotlib.pyplot as plt

def show_samples(folder, title, num=5):
    files = os.listdir(folder)[:num]
    plt.figure(figsize=(12, 6))
    for i, f in enumerate(files):
        img = cv2.imread(os.path.join(folder, f))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.subplot(1, num, i+1)
        plt.imshow(img)
        plt.title(f"{title} {i+1}")
        plt.axis('off')
    plt.show()

show_samples("data/front", "Front", 5)
show_samples("data/rear", "Rear", 5)