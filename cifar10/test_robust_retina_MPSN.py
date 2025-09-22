import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from spikingjelly.activation_based import neuron, functional, surrogate, layer
# from torch.utils.tensorboard import SummaryWriter
import os
import time
import argparse
from torch.cuda import amp
import sys
import datetime
from models.neurons import *



from torch.utils.data.dataloader import default_collate
from torchvision.transforms import autoaugment, transforms
from torchvision.transforms.functional import InterpolationMode

import numpy as np
import random


# 固定随机数种子
def setup_seed(seed):
    random.seed(seed)   # Python的随机性
    os.environ['PYTHONHASHSEED'] = str(seed)    # 设置Python哈希种子，为了禁止hash随机化，使得实验可复现
    np.random.seed(seed)   # numpy的随机性
    torch.manual_seed(seed)   # torch的CPU随机性，为CPU设置随机种子
    torch.cuda.manual_seed(seed)   # torch的GPU随机性，为当前GPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.   torch的GPU随机性，为所有GPU设置随机种子
    torch.backends.cudnn.benchmark = False   # if benchmark=True, deterministic will be False
    torch.backends.cudnn.deterministic = True   # 选择确定性算法

torch.autograd.set_detect_anomaly(True)
setup_seed(100)

class ClassificationPresetTrain:
    def __init__(
        self,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        interpolation=InterpolationMode.BILINEAR,
        hflip_prob=0.5,
        auto_augment_policy=None,
        random_erase_prob=0.0,
    ):
        trans = []
        if hflip_prob > 0:
            trans.append(transforms.RandomHorizontalFlip(hflip_prob))
        if auto_augment_policy is not None:
            if auto_augment_policy == "ra":
                trans.append(autoaugment.RandAugment(interpolation=interpolation))
            elif auto_augment_policy == "ta_wide":
                trans.append(autoaugment.TrivialAugmentWide(interpolation=interpolation))
            else:
                aa_policy = autoaugment.AutoAugmentPolicy(auto_augment_policy)
                trans.append(autoaugment.AutoAugment(policy=aa_policy, interpolation=interpolation))
        trans.extend(
            [
                transforms.PILToTensor(),
                transforms.ConvertImageDtype(torch.float),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        if random_erase_prob > 0:
            trans.append(transforms.RandomErasing(p=random_erase_prob))

        self.transforms = transforms.Compose(trans)

    def __call__(self, img):
        return self.transforms(img)

def to_c_last(x_seq: torch.Tensor):
    if x_seq.dim() == 3:
        # [T, N, C]
        return x_seq
    else:
        return x_seq.transpose(2, -1)


def create_neuron(neu: str, **kwargs):
    if neu == 'if5':
        return IFNode5(T=kwargs['T'], surrogate_function=kwargs['surrogate_function'])

class CIFAR10Net(nn.Module):
    def __init__(self, channels, neu: str, T: int):
        super().__init__()
        conv = []

        for i in range(2):
            for j in range(3):
                if conv.__len__() == 0:
                    in_channels = 3
                else:
                    in_channels = channels
                conv.append(layer.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False))
                conv.append(layer.BatchNorm2d(channels))
                conv.append(neuron.ParametricLIFNode(surrogate_function=surrogate.ATan()))

            conv.append(layer.AvgPool2d(2, 2))

        self.conv = nn.Sequential(*conv)


        self.fc = nn.Sequential(
            layer.Flatten(),
            layer.Linear(channels * 8 * 8, channels * 8 * 8 // 4),
            create_neuron(neu, features=channels * 8 * 8 // 4, surrogate_function=surrogate.ATan(), T=T),
            layer.Linear(channels * 8 * 8 // 4, 10),
        )

        functional.set_step_mode(self, 'm')

    def forward(self, x_seq: torch.Tensor):
        return self.fc(self.conv(x_seq))


# 定义递归函数来查找模块
def find_modules(module, module_type, module_name=''):
    modules = []
    if isinstance(module, module_type) and (module_name == '' or module_name == module._get_name()):
        modules.append(module)
    for name, child_module in module.named_children():
        modules.extend(find_modules(child_module, module_type, module_name))
    return modules

def test_all(test_data_loader, net, args):
    net.eval()
    test_loss = 0
    test_acc = 0
    test_samples = 0
    with torch.no_grad():
        for img, label in test_data_loader:
            img = img.to(args.device)
            label = label.to(args.device)
            if args.T > 1:
                # img = img.unsqueeze(0).repeat(args.T, 1, 1, 1, 1)
                y = net(img).mean(0)
            else:
                y = net(img)
            loss = F.cross_entropy(y, label)
            test_samples += label.numel()
            test_loss += loss.item() * label.numel()
            test_acc += (y.argmax(1) == label).float().sum().item()
            functional.reset_net(net)
    test_time = time.time()
    test_loss /= test_samples
    test_acc /= test_samples
    return test_acc
def main():
    dataset_root_dir = '/data/cifar_10'

    parser = argparse.ArgumentParser(description='Classify CIFAR10')
    parser.add_argument('-device', default='cuda:3', help='device')
    parser.add_argument('-b', default=4, type=int, help='batch size')
    parser.add_argument('-epochs', default=64, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('-j', default=0, type=int, metavar='N',
                        help='number of data loading workers (default: 4)')
    parser.add_argument('-data-dir', default=dataset_root_dir, type=str, help='root dir of the CIFAR10 dataset')
    parser.add_argument('-out-dir', type=str, default='./logs_cf10_pmsn', help='root dir for saving logs and checkpoint')
    parser.add_argument('-resume', type=str, help='resume from the checkpoint path')
    parser.add_argument('-amp', action='store_true', help='automatic mixed precision training')
    parser.add_argument('-opt', default='sgd',type=str, help='use which optimizer. SDG or AdamW')
    parser.add_argument('-momentum', default=0.9, type=float, help='momentum for SGD')
    parser.add_argument('-lr', default=0.1, type=float, help='learning rate')
    parser.add_argument('-channels', default=256, type=int, help='channels of CSNN')
    parser.add_argument('-T', default=4, type=int, help='number of time-steps')

    args = parser.parse_args()
    print(args)
    # loadpath_ = r''
    loadpath_ = r'pt/retina_mpsn'
    loadpath = loadpath_ + '/mpsn.pth'
    netname = 'retina_pmsn_0.1'
    print(loadpath)
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    distortions = [
        'gaussian_noise', 'shot_noise', 'impulse_noise',
        'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
        'snow', 'frost', 'fog', 'brightness',
        'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression',
        'speckle_noise', 'gaussian_blur', 'spatter', 'saturate'
    ]
    severities=[0,1,2,3,4]

    test_set = torchvision.datasets.CIFAR10(
            root=args.data_dir,
            train=False,
            transform=transform_test,
            download=True)
    
    test_data_loader = torch.utils.data.DataLoader(
        dataset=test_set,
        batch_size=args.b,
        shuffle=False,
        drop_last=False,
        num_workers=args.j,
        pin_memory=True
    )

    net = Retina_CIFAR10Net_PMSN(args.channels, args.T, 0.1)
    
    net.to(args.device)


    checkpoint = torch.load(loadpath, map_location='cpu')
    
    net.load_state_dict(checkpoint['net'],strict=True)
    test_val_ = test_all(test_data_loader, net, args)
    print(test_val_)

    import pandas as pd
    from CIFAR10_C import Cifar10_C
    data_csv = {'DataName': ['cifa10_c','cifa10_c','cifa10_c','cifa10_c','cifa10_c']}
    data_csv['without distur'] = [test_val_ for i in range(5)]
    data_csv['netname'] = [netname for i in range(5)]

    for distortion in distortions:
        test_acc_ = []
        for severity in severities:
            test_data = Cifar10_C(root=r'/zjh/data/CIFAR_10_C', distor=distortion, severity=severity,
                                  transform=transform_test)
            test_loader = torch.utils.data.DataLoader(dataset=test_data, batch_size=args.b, shuffle=False)
            test_val_ = test_all(test_loader, net, args)
            print('netname:[{}], distortion:[{}], severity:[{}], acc:[{}]'.format(netname, distortion, severity,
                                                                                        test_val_))
            test_acc_.append(test_val_)
        # test_acc.append(test_acc_)
        data_csv[distortion] = test_acc_
    df = pd.DataFrame(data_csv)
    df.to_csv(loadpath_ + r'/test_acc.csv', index=False)




if __name__ == '__main__':
    main()