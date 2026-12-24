# Data Directory

Raw dataset archives and extracted files are stored here at runtime and excluded from Git via `.gitignore`.

## Supported Datasets

1. **CIFAR-10** (primary benchmark): Automatically downloaded by `torchvision.datasets.CIFAR10` into `data/` on first run (~170 MB).
   - 50,000 training images (split deterministically into 45,000 train / 5,000 validation using a fixed seed)
   - 10,000 test images (strictly held out until final evaluation)
   - 10 classes, `32 x 32` RGB
2. **CIFAR-100** (optional): Automatically downloaded via `torchvision.datasets.CIFAR100`.
3. **Tiny ImageNet** (optional): Supported via `ImageFolder` when extracted under `data/tiny-imagenet-200/{train,val}`.
