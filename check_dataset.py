import os

# Location of our dataset
dataset_path = "dataset/att_faces"

# Get all individual folders
people = [
    folder for folder in os.listdir(dataset_path)
    if folder.startswith("s")
    and os.path.isdir(os.path.join(dataset_path, folder))
]

people.sort(key=lambda name: int(name[1:]))

total_images = 0

print("DATASET VERIFICATION")
print("--------------------")

for person in people:

    folder_path = os.path.join(dataset_path, person)

    images = [
        file for file in os.listdir(folder_path)
        if file.lower().endswith(".pgm")
    ]

    print(person, ":", len(images), "images")

    total_images += len(images)

print("--------------------")
print("Total individuals:", len(people))
print("Total images:", total_images)
