import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from spikingjelly.activation_based import neuron, functional, surrogate, layer
from spikingjelly.activation_based.auto_cuda import neuron_kernel as ac_neuron_kernel
# from torch.utils.tensorboard import SummaryWriter
import os
import time
import argparse
from torch.cuda import amp
import sys
import datetime
from .retina_model import Retina

from torch.utils.data.dataloader import default_collate
from torchvision.transforms import autoaugment, transforms
from torchvision.transforms.functional import InterpolationMode
from spikingjelly.clock_driven.neuron import (
    MultiStepLIFNode,
    MultiStepParametricLIFNode,
)

class PMSN(nn.Module):
    def __init__(self, T: int, neuron_size, surrogate_function: surrogate.SurrogateFunctionBase, use_read=True):
        super().__init__()
        self.surrogate_function = surrogate_function
        self.fc = nn.Linear(T, T)
        self.use_read = use_read
        print('use read', self.use_read)
        self.read = nn.Linear(neuron_size, neuron_size)
        self.neuron_m = nn.Parameter(torch.zeros((T, neuron_size)), requires_grad=(not use_read))
        self.memory_loss = nn.Parameter(torch.zeros(T, neuron_size), requires_grad=False)
        self.T = T
        self.neuron_size = neuron_size
        nn.init.constant_(self.fc.bias, -1)
        print('use pmsn')
    def forward(self, x_seq: torch.Tensor):
        # memory
        x_seq_ = x_seq
        if len(x_seq.shape) == 5:
            t, b, c, h, w = x_seq.shape
            if self.use_read:
                simil = (self.read(x_seq.flatten(3).mean(3)) - self.neuron_m.unsqueeze(1).repeat((1,b,1)))**2
                x_seq = (torch.softmax(simil,-1)).unsqueeze(3).unsqueeze(4) * x_seq + x_seq
            else:
                x_seq = x_seq + self.neuron_m.unsqueeze(1).unsqueeze(3).unsqueeze(4).repeat((1,b,1,h,w))
        elif len(x_seq.shape) == 3:
            t, b, c = x_seq.shape
            if self.use_read:
                simil = (self.read(x_seq) - self.neuron_m.unsqueeze(1).repeat((1,b,1)))**2
                x_seq = torch.softmax(simil,-1) * x_seq + x_seq
            else:
                x_seq = x_seq + self.neuron_m.unsqueeze(1).repeat((1,b,1))
        h_seq = torch.addmm(self.fc.bias.unsqueeze(1), self.fc.weight, x_seq.flatten(1))
        spike = self.surrogate_function(h_seq)

        if self.training:
            self.memory_loss.data = (x_seq + h_seq.view(x_seq.shape)).reshape(t,b,c,-1).mean(1).mean(
                -1)
        return spike.view(x_seq.shape)

