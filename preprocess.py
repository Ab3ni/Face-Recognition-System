import cv2
import numpy as np
import os

# STEP 1: Define folder locations
dataset_path = "dataset/att_faces"
processed_path = "processed"

# Create processed folder if necessary
os.makedirs(processed_path, exist_ok=True)

# STEP 2: Create empty lists
images = []
labels = []

# STEP 3: Select 20 individuals
for person in range(1, 21):

    folder = f"s{person}"
    folder_path = os.path.join(dataset_path, folder)

    # STEP 4: Read 10 images per individual
    for image_number in range(1, 11):

        image_path = os.path.join(
            folder_path,
            f"{image_number}.pgm"
        )

        # Load image in grayscale
        image = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE
        )

        # Check whether image loaded
        if image is None:
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        # STEP 5: Resize image
        image = cv2.resize(image, (64, 64))

        # STEP 6: Histogram equalisation
        image = cv2.equalizeHist(image)

        # STEP 7: Normalisation
        image = image.astype("float32") / 255.0

        # STEP 8: Store image and label
        images.append(image)
        labels.append(person)

# STEP 9: Convert to NumPy arrays
images = np.array(images)
labels = np.array(labels)

# STEP 10: Save processed dataset
np.savez_compressed(
    os.path.join(processed_path, "faces.npz"),
    images=images,
    labels=labels
)

# STEP 11: Display results
print("PREPROCESSING SUCCESSFUL")
print("------------------------")
print("Total images:", len(images))
print("Image dimensions:", images.shape)
print("Number of individuals:", len(np.unique(labels)))
print("Labels:", labels.shape)
print("Saved to:", processed_path)
