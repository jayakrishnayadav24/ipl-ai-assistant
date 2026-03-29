import kagglehub

# Download latest version
path = kagglehub.dataset_download("suhanigupta04/ipl-dataset-20082024-with-match-features")

print("Path to dataset files:", path)