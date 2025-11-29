import numpy as np

labels = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
np.save("labels.npy", labels)
print("Labels updated and saved to 'labels.npy'")
