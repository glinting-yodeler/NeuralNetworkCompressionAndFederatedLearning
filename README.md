# Neural Network Compression and Federated Learning

A CS437 Deep Learning open-challenge project exploring two practical constraints: fitting an image classifier into a smaller, faster model and training across clients with unequal data distributions.

## Model compression

[`PA6 Part 1`](pa6-compression-federated/27100119_PA6_1.ipynb) compares unstructured and structured pruning, independent ResNet-18 training, and knowledge distillation variants on CIFAR-100. The distilled-and-pruned ResNet-18 reached **61.63% accuracy**, **3,375,135 nonzero parameters**, **69.9% sparsity**, and **5.14 ms measured latency** in the notebook's comparison table. The baseline ResNet-34 recorded 60.44% accuracy and 9.77 ms. Unstructured sparsity is not equivalent to a smaller serialized model; the notebook's size figures should not be interpreted as a compressed file size.

## Federated learning

[`PA6 Part 2`](pa6-compression-federated/27100119_PA6_2.ipynb) builds the client/server training infrastructure, compares FedAvg with FedProx on non-IID clients, and tests fairness-aware aggregation. In the recorded experiment, the fairness-aware variant improved worst-client accuracy from **77.5% (FedAvg)** to **80.0%**, with client-accuracy variance falling from **0.0055 to 0.0012**. Its global mean accuracy was lower (61.75% versus 62.87%), showing a real tradeoff.

## Reproducing the work

The repository contains the two submitted notebooks with saved outputs and generated images removed. Reproducing the measurements requires the assignment datasets, a suitable PyTorch environment, and the training configuration in each notebook. These numbers are from course experiments; neither result is presented as a general benchmark or production deployment.
