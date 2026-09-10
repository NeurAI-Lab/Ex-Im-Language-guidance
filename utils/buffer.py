# Copyright 2022-present, Lorenzo Bonicelli, Pietro Buzzega, Matteo Boschini, Angelo Porrello, Simone Calderara.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import os
from copy import deepcopy
from typing import Tuple

import numpy as np
import torch
from torchvision import transforms


def icarl_replay(self, dataset, val_set_split=0):
    """
    Merge the replay buffer with the current task data.
    Optionally split the replay buffer into a validation set.

    :param self: the model instance
    :param dataset: the dataset
    :param val_set_split: the fraction of the replay buffer to be used as validation set
    """

    if self.task > 0:
        buff_val_mask = torch.rand(len(self.buffer)) < val_set_split
        # train_data = dataset.train_loader.dataset.data if hasattr(dataset.train_loader.dataset, 'data') else dataset.train_loader.dataset.samples
        val_train_mask = torch.zeros(len(dataset.train_loader.dataset.data)).bool()
        val_train_mask[torch.randperm(len(dataset.train_loader.dataset.data))[:buff_val_mask.sum()]] = True

        if val_set_split > 0:
            self.val_loader = deepcopy(dataset.train_loader)

        data_concatenate = torch.cat if type(dataset.train_loader.dataset.data) == torch.Tensor else np.concatenate
        need_aug = hasattr(dataset.train_loader.dataset, 'not_aug_transform')
        if not need_aug:
            refold_transform = lambda x: x.cpu()
        else:
            # Fetch the first image from the dataset
            if hasattr(dataset.train_loader.dataset, 'samples'):  # For ImageFolder
                first_image_path, _ = dataset.train_loader.dataset.samples[0]
                first_image = dataset.train_loader.dataset.loader(first_image_path)
            elif hasattr(dataset.train_loader.dataset, 'imlist'):  # For ImageFilelist
                first_image_path, _ = dataset.train_loader.dataset.imlist[0]
                first_image = dataset.train_loader.dataset.loader(
                    os.path.join(dataset.train_loader.dataset.root, first_image_path))
            data_shape = first_image.size  # This gives (width, height) for PIL images

            if data_shape == 3:
                refold_transform = lambda x: (x.cpu()*255).permute([0, 2, 3, 1]).numpy().astype(np.uint8)
            elif data_shape == 2:
                refold_transform = lambda x: (x.cpu()*255).squeeze(1).type(torch.uint8)

        # REDUCE AND MERGE TRAINING SET
        dataset.train_loader.dataset.targets = np.concatenate([
            dataset.train_loader.dataset.targets[~val_train_mask],
            self.buffer.labels.cpu().numpy()[:len(self.buffer)][~buff_val_mask]
            ])
        dataset.train_loader.dataset.data = data_concatenate([
            dataset.train_loader.dataset.data[~val_train_mask],
            refold_transform((self.buffer.examples)[:len(self.buffer)][~buff_val_mask])
            ])

        if val_set_split > 0:
            # REDUCE AND MERGE VALIDATION SET
            self.val_loader.dataset.targets = np.concatenate([
                self.val_loader.dataset.targets[val_train_mask],
                self.buffer.labels.cpu().numpy()[:len(self.buffer)][buff_val_mask]
                ])
            self.val_loader.dataset.data = data_concatenate([
                self.val_loader.dataset.data[val_train_mask],
                refold_transform((self.buffer.examples)[:len(self.buffer)][buff_val_mask])
                ])

def icarl_replay_dn4il(self, dataset, val_set_split=0):
    if self.task > 0:
        # Split the buffer into validation and training sets
        buff_val_mask = torch.rand(len(self.buffer)) < val_set_split
        num_samples = len(dataset.train_loader.dataset.imlist)
        val_train_mask = torch.zeros(num_samples).bool()
        val_train_mask[torch.randperm(num_samples)[:buff_val_mask.sum()]] = True

        if val_set_split > 0:
            self.val_loader = deepcopy(dataset.train_loader)

        # Merge and reduce training set
        train_imlist = [dataset.train_loader.dataset.imlist[i] for i in range(num_samples) if not val_train_mask[i]]
        buffer_imlist = [(self.buffer.img_paths[i], int(self.buffer.labels[i].cpu()))
                         for i in range(len(self.buffer)) if not buff_val_mask[i]]
        dataset.train_loader.dataset.imlist = train_imlist + buffer_imlist
        dataset.train_loader.dataset.targets = np.array(
            [im[1] for im in dataset.train_loader.dataset.imlist]
        )

        # Merge and reduce validation set, if applicable
        if val_set_split > 0:
            val_imlist = [dataset.train_loader.dataset.imlist[i] for i in range(num_samples) if val_train_mask[i]]
            buffer_val_imlist = [
                (self.buffer.img_paths[i], int(self.buffer.labels[i].cpu()))
                for i in range(len(self.buffer)) if buff_val_mask[i]
            ]
            self.val_loader.dataset.imlist = val_imlist + buffer_val_imlist
            self.val_loader.dataset.targets = np.array(
                [im[1] for im in self.val_loader.dataset.imlist]
            )

def icarl_replay_imagefolder(self, dataset, val_set_split=0):
    """
    Replay function adapted for ImageFolderTrain dataloader.
    """
    if self.task > 0:
        # Split the buffer into validation and training sets
        buff_val_mask = torch.rand(len(self.buffer)) < val_set_split
        num_samples = len(dataset.train_loader.dataset.samples)
        val_train_mask = torch.zeros(num_samples).bool()
        val_train_mask[torch.randperm(num_samples)[:buff_val_mask.sum()]] = True

        if val_set_split > 0:
            self.val_loader = deepcopy(dataset.train_loader)

        # Merge and reduce training set
        train_samples = [dataset.train_loader.dataset.samples[i] for i in range(num_samples) if not val_train_mask[i]]
        buffer_samples = [
            (self.buffer.img_paths[i], int(self.buffer.labels[i].cpu()))
            for i in range(len(self.buffer)) if not buff_val_mask[i]
        ]
        dataset.train_loader.dataset.samples = train_samples + buffer_samples

        # Update targets in the dataset
        dataset.train_loader.dataset.targets = [
            sample[1] for sample in dataset.train_loader.dataset.samples
        ]

        # Merge and reduce validation set, if applicable
        if val_set_split > 0:
            val_samples = [dataset.train_loader.dataset.samples[i] for i in range(num_samples) if val_train_mask[i]]
            buffer_val_samples = [
                (self.buffer.img_paths[i], int(self.buffer.labels[i].cpu()))
                for i in range(len(self.buffer)) if buff_val_mask[i]
            ]
            self.val_loader.dataset.samples = val_samples + buffer_val_samples
            self.val_loader.dataset.targets = [
                sample[1] for sample in self.val_loader.dataset.samples
            ]


def reservoir(num_seen_examples: int, buffer_size: int) -> int:
    """
    Reservoir sampling algorithm.
    :param num_seen_examples: the number of seen examples
    :param buffer_size: the maximum buffer size
    :return: the target index if the current image is sampled, else -1
    """
    if num_seen_examples < buffer_size:
        return num_seen_examples

    rand = np.random.randint(0, num_seen_examples + 1)
    if rand < buffer_size:
        return rand
    else:
        return -1


def ring(num_seen_examples: int, buffer_portion_size: int, task: int) -> int:
    return num_seen_examples % buffer_portion_size + task * buffer_portion_size


class Buffer:
    """
    The memory buffer of rehearsal method.
    """
    def __init__(self, buffer_size, device, n_tasks=None, mode='reservoir'):
        assert mode in ['ring', 'reservoir']
        self.buffer_size = buffer_size
        self.device = device
        self.num_seen_examples = 0
        self.functional_index = eval(mode)
        if mode == 'ring':
            assert n_tasks is not None
            self.task_number = n_tasks
            self.buffer_portion_size = buffer_size // n_tasks
        self.attributes = ['examples', 'labels', 'logits', 'task_labels', 'img_paths']

    def to(self, device):
        self.device = device
        for attr_str in self.attributes:
            if hasattr(self, attr_str):
                setattr(self, attr_str, getattr(self, attr_str).to(device))
        return self

    def __len__(self):
        return min(self.num_seen_examples, self.buffer_size)


    def init_tensors(self, examples: torch.Tensor, labels: torch.Tensor,
                     logits: torch.Tensor, task_labels: torch.Tensor, img_paths) -> None:
        """
        Initializes just the required tensors.
        :param examples: tensor containing the images
        :param labels: tensor containing the labels
        :param logits: tensor containing the outputs of the network
        :param task_labels: tensor containing the task labels
        """
        for attr_str in self.attributes:
            attr = eval(attr_str)
            if attr is not None and not hasattr(self, attr_str):
                if isinstance(attr, (tuple, list)):  # Handle non-tensor attributes
                    setattr(self, attr_str, [None] * self.buffer_size)  # Initialize as a list
                else:
                    typ = torch.int64 if attr_str.endswith('els') else torch.float32
                    setattr(self, attr_str, torch.zeros((self.buffer_size,
                            *attr.shape[1:]), dtype=typ, device=self.device))

    def add_data(self, examples, labels=None, logits=None, task_labels=None, img_paths=None):
        """
        Adds the data to the memory buffer according to the reservoir strategy.
        :param examples: tensor containing the images
        :param labels: tensor containing the labels
        :param logits: tensor containing the outputs of the network
        :param task_labels: tensor containing the task labels
        :return:
        """
        if not hasattr(self, 'examples'):
            self.init_tensors(examples, labels, logits, task_labels, img_paths)

        for i in range(examples.shape[0]):
            index = reservoir(self.num_seen_examples, self.buffer_size)
            self.num_seen_examples += 1
            if index >= 0:
                self.examples[index] = examples[i].to(self.device)
                if labels is not None:
                    self.labels[index] = labels[i].to(self.device)
                if logits is not None:
                    self.logits[index] = logits[i].to(self.device)
                if task_labels is not None:
                    self.task_labels[index] = task_labels[i].to(self.device)
                if img_paths is not None:
                    self.img_paths[index] = img_paths[i]

    def get_data(self, size: int, transform: transforms=None, shape_transforms=None, return_index=False) -> Tuple:
        """
        Random samples a batch of size items.
        :param size: the number of requested items
        :param transform: the transformation to be applied (data augmentation)
        :return:
        """
        if size > min(self.num_seen_examples, self.examples.shape[0]):
            size = min(self.num_seen_examples, self.examples.shape[0])

        choice = np.random.choice(min(self.num_seen_examples, self.examples.shape[0]),
                                  size=size, replace=False)

        if shape_transforms:
            transform = shape_transforms
        elif transform is None: transform = lambda x: x
        ret_tuple = (torch.stack([transform(ee.cpu())
                            for ee in self.examples[choice]]).to(self.device),)
        for attr_str in self.attributes[1:]:
            if hasattr(self, attr_str):
                attr = getattr(self, attr_str)
                ret_tuple += (attr[choice],)

        if not return_index:
            return ret_tuple
        else:
            return (torch.tensor(choice).to(self.device), ) + ret_tuple

        return ret_tuple

    def get_data_by_index(self, indexes, transform: transforms=None) -> Tuple:
        """
        Returns the data by the given index.
        :param index: the index of the item
        :param transform: the transformation to be applied (data augmentation)
        :return:
        """
        if transform is None: transform = lambda x: x
        ret_tuple = (torch.stack([transform(ee.cpu())
                            for ee in self.examples[indexes]]).to(self.device),)
        for attr_str in self.attributes[1:]:
            if hasattr(self, attr_str):
                attr = getattr(self, attr_str).to(self.device)
                ret_tuple += (attr[indexes],)
        return ret_tuple


    def is_empty(self) -> bool:
        """
        Returns true if the buffer is empty, false otherwise.
        """
        if self.num_seen_examples == 0:
            return True
        else:
            return False

    def get_all_data(self, transform: transforms=None) -> Tuple:
        """
        Return all the items in the memory buffer.
        :param transform: the transformation to be applied (data augmentation)
        :return: a tuple with all the items in the memory buffer
        """
        if transform is None: transform = lambda x: x
        ret_tuple = (torch.stack([transform(ee.cpu())
                            for ee in self.examples]).to(self.device),)
        for attr_str in self.attributes[1:]:
            if hasattr(self, attr_str):
                attr = getattr(self, attr_str)
                ret_tuple += (attr,)
        return ret_tuple

    def empty(self) -> None:
        """
        Set all the tensors to None.
        """
        for attr_str in self.attributes:
            if hasattr(self, attr_str):
                delattr(self, attr_str)
        self.num_seen_examples = 0
