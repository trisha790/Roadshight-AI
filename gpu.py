import torch

print("PyTorch Version:", torch.__version__)

print("MPS Built:", torch.backends.mps.is_built())
print("MPS Available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    print("SUCCESS! Apple GPU is available.")
else:
    print("MPS not available. We will use CPU.")