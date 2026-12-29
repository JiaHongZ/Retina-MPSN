# Retina-MPSN

> **Paper:** [Enhancing robustness of spiking neural networks through retina-like coding and memory-based neurons](https://doi.org/10.1016/j.neunet.2025.107950) · **DOI:** [10.1016/j.neunet.2025.107950](https://doi.org/10.1016/j.neunet.2025.107950) · **Journal:** Neural Networks (2026)

Official research code for corruption-robust spiking neural networks using retina-like coding and memory-based spiking neurons (MSN/MPSN). Experiments include CIFAR-10-C and ImageNet-C.

**Research topics:** spiking neural networks; corruption robustness; retina-like coding; memory-based spiking neurons; CIFAR-10-C; ImageNet-C.

**Citation:** See [CITATION.cff](CITATION.cff) for machine-readable citation metadata and the canonical published article DOI.

This repository provides the official implementation of our paper "Enhancing Robustness of Spiking Neural Networks Through Retina-Like Coding and Memory-Based Neurons", accepted by Neural Networks.

The code is modified by https://github.com/fangwei123456/Parallel-Spiking-Neuron.

Note: In the codebase, **PMSN (or pmsn)** refers to **MPSN** as described in the paper.

## Datasets:

This paper use CIFAR-10, ImageNet, and robustness benchmarks CIFAR-10-C and IMAGENET-C. 


- **Download the CIFAR-10-C and IMAGENET-C**:
  - [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://github.com/hendrycks/robustness) and put it in `/zjh/data/`.


- **Download the Pre-trained Weights**:
  通过网盘分享的文件：
链接: https://pan.baidu.com/s/1dQVoMETPWJrHKA2XHBtYHg?pwd=fdqy 提取码: fdqy 复制这段内容后打开百度网盘手机App，操作更方便哦 
--来自百度网盘超级会员v9的分享

## CIFAR-10

- **Training**:
  - Run the following command to train the model:
    ```bash
    cd cifar10
    python train_cf10_MPSN_retina.py -amp -opt sgd -channels 256 -epochs 1024 -device cuda:0 -T 4 -b 128 -mode 'train'  -method retina_mpsn -m_weight 0.1
    ```

- **Testing**:
  - Run the following command to test the model:
    ```bash
    cd cifar10
    python test_robust_retina_MPSN.py
    ```

## ImageNet

  - Put the pre-trained psn weights in ./psn
    
  - **Training**:
    ```bash
    cd imagenet

    CUDA_VISIBLE_DEVICES=0 nohup python train_retina_pMSN.py --cos_lr_T 320 --weight-decay 0.01 --model sew_resnet18 --output-dir ./logspmsn-retina \
        --tb --print-freq 4096 --amp --cache-dataset --T 4 --lr 0.1 -j 4 --epoch 320 --data-path /zjh/data/imagenet1_k \
        --load /zjh/Memory-Spiking-Neuron/resnet18-f37072fd.pth --resume ./psn/sew_resnet18_b64_lr0.1_T4_coslr320_sgd_8gpu_load_tet/checkpoint_max_test_acc1.pth \
        --tet -b 128 > retina_pmsn-18.out &

    CUDA_VISIBLE_DEVICES=0 nohup python train_retina_pMSN.py --cos_lr_T 320 --weight-decay 0.01 --model sew_resnet34 --output-dir ./logspmsn-retina \
        --tb --print-freq 4096 --amp --cache-dataset --T 4 --lr 0.1 -j 4 --epoch 320 --data-path /zjh/data/imagenet1_k \
        --load /zjh/Memory-Spiking-Neuron/resnet34-b627a593.pth --resume ./psn/sew_resnet34_b32_lr0.1_T4_coslr320_sgd_8gpu_load_tet/checkpoint_max_test_acc1.pth \
        --tet -b 128 > retina_pmsn-34.out &

    CUDA_VISIBLE_DEVICES=0,1,2,3 nohup python -m torch.distributed.launch --master_port 29507 --nproc_per_node=3 --use_env train_retina_mpsn_50.py \
        --cos_lr_T 320 --model sew_resnet50 --output-dir ./logspmsn-retina --tb --print-freq 4096 --amp --cache-dataset --T 4 \
        --lr 0.01 -j 4 --epoch 320 --data-path /zjh/data/imagenet1_k \
        --resume ./psn/sew_resnet50_b64_lr0.01_T4_coslr320_sgd_4gpu_load_tet/checkpoint_max_test_acc1.pth \
        --tet -b 64 > retina_pmsn-50.out &
    ```

  - **Testing**:
    ```bash
    cd imagenet

    CUDA_VISIBLE_DEVICES=1 python test_robust_retina_mpsn.py --test-only -b 32 --model sew_resnet18 --data-path /zjh/data/imagenet1_k --resume ./logspmsn-retina/sew_resnet18/checkpoint.pth
    CUDA_VISIBLE_DEVICES=2 python test_robust_retina_mpsn.py --test-only -b 32 --model sew_resnet34 --data-path /zjh/data/imagenet1_k --resume ./logspmsn-retina/sew_resnet34/checkpoint.pth
    CUDA_VISIBLE_DEVICES=0 python test_robust_retina_mpsn_50.py --test-only -b 32 --model sew_resnet50 --data-path /zjh/data/imagenet1_k --resume ./logspmsn-retina/sew_resnet50/checkpoint.pth
    ```
