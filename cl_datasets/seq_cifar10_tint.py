from typing import Tuple
import clip
import torch
import torchvision
import torchvision.transforms as transforms
from backbone.ResNet import *
from backbone.ResNet_mam import *
from backbone.ResNet_mam_llm import *
from PIL import Image
from torchvision.datasets import CIFAR10
import os
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from cl_datasets.transforms.denormalization import DeNormalize
from cl_datasets.utils.continual_dataset import (ContinualDataset, store_masked_loaders)
from cl_datasets.utils.validation import get_train_val

class TCIFAR10(CIFAR10):
    """Workaround to avoid printing the already downloaded messages."""
    def __init__(self, root, train=True, transform=None,
                 target_transform=None, download=False) -> None:
        self.root = root
        super(TCIFAR10, self).__init__(root, train, transform, target_transform, download=not self._check_integrity())

class MyCIFAR10(CIFAR10):
    """
    Overrides the CIFAR10 dataset to change the getitem function.
    """
    def __init__(self, root, train=True, transform=None,
                 target_transform=None, download=False) -> None:
        self.not_aug_transform = transforms.Compose([transforms.ToTensor()])
        self.root = root
        super(MyCIFAR10, self).__init__(root, train, transform, target_transform, download=not self._check_integrity())

    def __getitem__(self, index: int) -> Tuple[Image.Image, int, Image.Image]:
        """
        Gets the requested element from the dataset.
        :param index: index of the element to be returned
        :returns: tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], self.targets[index]

        # to return a PIL Image
        img = Image.fromarray(img, mode='RGB')
        original_img = img.copy()

        not_aug_img = self.not_aug_transform(original_img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        if hasattr(self, 'logits'):
            return img, target, not_aug_img, self.logits[index]

        return img, target, not_aug_img

VALID_SPURIOUS = ['class', 'task', 'category']


class SpuriousCIFAR10(torch.utils.data.Dataset):
    def __init__(self, dataset, xs_tint, ys, not_aug_xs):
        self.dataset = dataset
        self.data = xs_tint  # Keep the transformed images
        self.targets = ys  # Retain class labels
        self.not_aug_xs = not_aug_xs

    def __getitem__(self, index):
        return self.data[index], self.targets[index], self.not_aug_xs[index]

    def __len__(self):
        return len(self.targets)
def add_spurious(ds, mode):
    assert mode in VALID_SPURIOUS

    loader = DataLoader(ds, batch_size=32, num_workers=1,
                        pin_memory=False, shuffle=False)

    xs, ys, not_aug_xs = [], [], []
    for x, y, not_aug_x in loader:
        xs.append(x)
        ys.append(y)
        not_aug_xs.append(not_aug_x)
    xs = torch.cat(xs)
    ys = torch.cat(ys)
    not_aug_xs = torch.cat(not_aug_xs)

    torchvision.utils.save_image(not_aug_xs[:10], "sample_images.png", nrow=5)

    if mode == 'class':
        colors = torch.tensor([
            (0.7, 0.7, 0.7),  # Grey
            (1.0, 0.5, 0.5),  # Light Red
            (0.5, 1.0, 0.5),  # Light Green
            (0.5, 0.5, 1.0),  # Light Blue
            (1.0, 1.0, 0.5),  # Yellow
            (0.5, 1.0, 1.0),  # Cyan
            (1.0, 0.5, 1.0),  # Magenta
            (0.8, 0.3, 0.3),  # Darker Red
            (0.3, 0.8, 0.3),  # Darker Green
            (0.3, 0.3, 0.8),  # Darker Blue
        ])
    elif mode == 'task':
        colors = torch.tensor([
            (1.0, 0.6, 0.6),  # Light Red
            (0.6, 1.0, 0.6),  # Light Green
            (0.6, 0.6, 1.0),  # Light Blue
            (1.0, 0.8, 0.5),  # Orange-Yellow
            (0.8, 1.0, 0.8)  # Soft Green
        ])
    elif mode == 'category':
        colors = torch.tensor([
            (1.0, 0.5, 0.5),  # Light Red for Vehicles (Car, Cargo Ship, Truck)
            (0.5, 1.0, 1.0),  # Cyan for Air (Airplane, Bird)
            (0.8, 0.8, 0.5)  # Yellowish for Animals (Cat, Deer, Dog, Frog, Horse)
        ])

    if mode == 'class':
        xs_tint = (not_aug_xs + colors[ys].unsqueeze(-1).unsqueeze(-1) / 3).clamp(0, 1)
    elif mode == 'task':
        task_ids = ys // 2
        xs_tint = (not_aug_xs + colors[task_ids].unsqueeze(-1).unsqueeze(-1) / 3).clamp(0, 1)
    elif mode == 'category':
        category_map = {0: 0, 8: 0, 9: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 2, 7: 2}
        category_ids = torch.tensor([category_map[y.item()] for y in ys])
        xs_tint = (not_aug_xs + colors[category_ids].unsqueeze(-1).unsqueeze(-1) / 3).clamp(0, 1)

    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2615]).view(1, 3, 1, 1)
    xs_tint = (xs_tint - mean) / std
    torchvision.utils.save_image(xs_tint[:10], "sample_tinted_images.png", nrow=5)

    return SpuriousCIFAR10(ds, xs_tint, ys, not_aug_xs)


class SequentialCIFAR10Tint(ContinualDataset):
    NAME = 'seq-cifar10-tint'
    SETTING = 'class-il'
    N_CLASSES_PER_TASK = 2
    N_TASKS = 5

    TRANSFORM = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2615))])



    def __init__(self, args): #'class' 'category'
        super().__init__(args)
        self.mode = self.args.tint_mode

    def get_data_loaders(self):
        transform = self.TRANSFORM
        test_transform = transforms.Compose([
            transforms.ToTensor(), self.get_normalization_transform()])

        train_dataset = MyCIFAR10(os.path.join(self.args.dataset_dir, 'CIFAR10'), train=True,
                                  download=True, transform=transform)
        train_dataset = add_spurious(train_dataset, self.mode)

        if self.args.validation:
            train_dataset, test_dataset = get_train_val(train_dataset, test_transform, self.NAME)
        else:
            test_dataset = TCIFAR10(os.path.join(self.args.dataset_dir, 'CIFAR10'), train=False,
                                    download=True, transform=test_transform)
            # test_dataset = add_spurious(test_dataset, self.mode)

        train, test = store_masked_loaders(train_dataset, test_dataset, self)
        return train, test

    @staticmethod
    def get_transform():
        transform = transforms.Compose(
            [transforms.ToPILImage(), SequentialCIFAR10Tint.TRANSFORM])
        return transform

    def get_backbone(self):
        if self.args.arch == 'resnet18':
            return resnet18(SequentialCIFAR10Tint.N_CLASSES_PER_TASK
                                * SequentialCIFAR10Tint.N_TASKS, pretrained=self.args.pretrained)
        elif self.args.arch == 'resnet18mam':
            return resnet18mam(SequentialCIFAR10Tint.N_CLASSES_PER_TASK
                                * SequentialCIFAR10Tint.N_TASKS)
        elif self.args.arch == 'resnet50mam':
            return resnet50mam(SequentialCIFAR10Tint.N_CLASSES_PER_TASK
                                * SequentialCIFAR10Tint.N_TASKS)
        elif self.args.arch == 'resnet18mamllm':
            return resnet18mamllm(SequentialCIFAR10Tint.N_CLASSES_PER_TASK
                                * SequentialCIFAR10Tint.N_TASKS, 64, self.args.llm_block)
        else:
            raise (RuntimeError("architecture type not found"))

    @staticmethod
    def get_loss():
        return F.cross_entropy

    @staticmethod
    def get_normalization_transform():
        transform = transforms.Normalize((0.4914, 0.4822, 0.4465),
                                         (0.2470, 0.2435, 0.2615))
        return transform

    @staticmethod
    def get_denormalization_transform():
        transform = DeNormalize((0.4914, 0.4822, 0.4465),
                                (0.2470, 0.2435, 0.2615))
        return transform

    @staticmethod
    def get_scheduler(model, args):
        return None

    @staticmethod
    def get_epochs():
        return 50

    @staticmethod
    def get_batch_size():
        return 32

    @staticmethod
    def get_minibatch_size():
        return SequentialCIFAR10Tint.get_batch_size()
