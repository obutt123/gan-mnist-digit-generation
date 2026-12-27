# GAN: MNIST Handwritten Digit Generation (PyTorch)

Generative Adversarial Network that learns to generate images of handwritten digits from random noise.

## Architecture

- **Generator**: ConvTranspose2d → BatchNorm2d → ReLU blocks, ending with Tanh (noise 100 → 32×32 image)
- **Discriminator**: Conv2d → BatchNorm2d → ReLU blocks, ending with Sigmoid (32×32 image → real/fake probability)
- **Loss**: Binary Cross-Entropy (`nn.BCELoss`)
- **Optimizers**: Adam (separate for generator and discriminator)

## Training

- Alternating discriminator and generator updates per batch
- Training monitor tracks generator/discriminator losses, FID, and number of distinct digits produced
- Best generator/discriminator pair (lowest FID) saved as `best_generator.pth` and `best_discriminator.pth`

## Dataset

MNIST — 60,000 28×28 grayscale handwritten digits (resized to 32×32 and normalized to [-1, 1]).
- Hugging Face: https://huggingface.co/datasets/DATAML200/mnist
- Downloads automatically via `torchvision` into `dataset/` at runtime (not stored in repo).

## Run

```bash
pip install -r requirements.txt
jupyter notebook Main.ipynb