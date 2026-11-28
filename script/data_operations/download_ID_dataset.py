import kagglehub

# Download latest version
path = kagglehub.dataset_download("tapakah68/selfies-id-images-dataset")

print("Path to dataset files:", path)