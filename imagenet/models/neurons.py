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

# parallel
class PMSN(nn.Module):
    def __init__(self, T: int, neuron_size, surrogate_function: surrogate.SurrogateFunctionBase, m_weight=0.01):
        super().__init__()
        self.surrogate_function = surrogate_function
        self.fc = nn.Linear(T, T)
        self.neuron_m = nn.Parameter(torch.zeros((T, neuron_size)), requires_grad=True)
        self.memory_loss = nn.Parameter(torch.zeros(T, neuron_size), requires_grad=False)
        self.T = T
        self.neuron_size = neuron_size
        self.m_weight = m_weight
        nn.init.constant_(self.fc.bias, -1)
        print('use pmsn')
    def forward(self, x_seq: torch.Tensor):
        # memory
        t = x_seq.shape[0]
        b = x_seq.shape[1]
        c = x_seq.shape[2]
        simil = self.neuron_m.unsqueeze(1)
        if len(x_seq.shape) == 5:
            x_seq = self.m_weight * simil.unsqueeze(3).unsqueeze(4).repeat((1,1,1,x_seq.shape[-2], x_seq.shape[-1])) + x_seq
        elif len(x_seq.shape) == 3:
            x_seq = self.m_weight * simil + x_seq
        h_seq = torch.addmm(self.fc.bias.unsqueeze(1), self.fc.weight, x_seq.flatten(1))
        spike = self.surrogate_function(h_seq)
        if self.training:
            self.memory_loss.data = (x_seq + h_seq.view(x_seq.shape)).reshape(t,b,c,-1).mean(1).mean(
                -1)
        return spike.view(x_seq.shape)


class IFNode5(nn.Module):
    def __init__(self, T: int, surrogate_function: surrogate.SurrogateFunctionBase):
        super().__init__()
        self.surrogate_function = surrogate_function
        self.fc = nn.Linear(T, T)
        nn.init.constant_(self.fc.bias, -1)

    def forward(self, x_seq: torch.Tensor):
        # x_seq.shape = [T, N, *]
        h_seq = torch.addmm(self.fc.bias.unsqueeze(1), self.fc.weight, x_seq.flatten(1))
        spike = self.surrogate_function(h_seq)
        return spike.view(x_seq.shape)

def create_neuron(neu: str, **kwargs):
    if neu == 'if5':
        return IFNode5(T=kwargs['T'], surrogate_function=kwargs['surrogate_function'])