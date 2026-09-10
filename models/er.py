# Copyright 2020-present, Pietro Buzzega, Matteo Boschini, Angelo Porrello, Davide Abati, Simone Calderara.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch

from models.utils.continual_model import ContinualModel
from utils.args import *
from utils.buffer import Buffer
import torchvision.transforms as transforms
from utils.aux_utils import transform_sobel_edge

def get_parser() -> ArgumentParser:
    parser = ArgumentParser(description='Continual learning via'
                                        ' Experience Replay.')
    add_management_args(parser)
    add_experiment_args(parser)
    add_rehearsal_args(parser)
    return parser


class Er(ContinualModel):
    NAME = 'er'
    COMPATIBILITY = ['class-il', 'domain-il', 'task-il', 'general-continual']

    def __init__(self, backbone, loss, args, transform):
        super(Er, self).__init__(backbone, loss, args, transform)
        self.buffer = Buffer(self.args.buffer_size, self.device)
        self.addit_models = ['net']
        self.shape_transform = transforms.Compose([transforms.ToPILImage(),
                                                   transform_sobel_edge(args),
                                                   transforms.RandomCrop(32, padding=4),
                                                   transforms.RandomHorizontalFlip(),
                                                   transforms.ToTensor(),
                                                   ])

    def observe(self, inputs, labels, not_aug_inputs, dataset=None):

        real_batch_size = inputs.shape[0]

        self.opt.zero_grad()
        if not self.buffer.is_empty():
            if self.args.rehearsal == 'shape':
                buf_inputs, buf_labels = self.buffer.get_data(
                    self.args.minibatch_size, transform=self.transform, shape_transforms=self.shape_transform)
            else:
                buf_inputs, buf_labels = self.buffer.get_data(self.args.minibatch_size, transform=self.transform)

            inputs = torch.cat((inputs, buf_inputs))
            labels = torch.cat((labels, buf_labels))


        if self.args.arch == 'clip_vit':
            out = self.net(inputs)
            outputs, features = out.pooler_output, out.last_hidden_state.mean(dim=1)
        elif self.args.arch == 'vittiny' or self.args.arch == 'vittinyllm':
            outputs, _ = self.net(inputs)
        else:
            outputs = self.net(inputs)

        loss = self.loss(outputs, labels)
        loss.backward()
        self.opt.step()

        self.buffer.add_data(examples=not_aug_inputs,
                             labels=labels[:real_batch_size])

        return loss.item()

    def end_task(self, dataset):
        print('Saving Model')
        self.task += 1
        self.save_models(dataset)
