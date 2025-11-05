import sys
sys.path.append("../Utils")
import utils3 as utils
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class Block(nn.Module):
    """A basic block used to build ResNet."""

    def __init__(self, num_channels, height, width, use_silu=False, use_layernorm=False):
        """Initialize a building block for ResNet.

        Argument:
            num_channels: the number of channels of the input to Block, and
                          the number of channels of conv layers of Block.
            height: height of channel
            width: width of channel
            use_silu: if true, use SiLU, otherwise use ReLU
            use_layernorm: if true, use layer norm with [num_channels, height, width] features,
                           otherwise use batch norm with num_channels features
        """
        super(Block, self).__init__()
        self.use_layernorm = use_layernorm
         # First convolution with batch/layer norm and activation
        self.conv1 = nn.Sequential(
                        nn.Conv2d(num_channels, num_channels, kernel_size=3, stride=1, padding=1, bias=False),
                        nn.BatchNorm2d(num_channels) if not use_layernorm else nn.LayerNorm([num_channels, height, width]),
                        nn.ReLU() if not use_silu else nn.SiLU())
        self.conv2 = nn.Sequential(
                        nn.Conv2d(num_channels, num_channels, kernel_size=3, stride=1, padding=1, bias=False),
                        nn.BatchNorm2d(num_channels) if not use_layernorm else nn.LayerNorm([num_channels, height, width]))
        self.relu = nn.ReLU() if not use_silu else nn.SiLU()

    def forward(self, x):
        """
        The input will have shape (N, num_channels, H, W),
        where N is the batch size, and H and W give the shape of each channel.

        The output should have the same shape as input.
        """
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        out += residual
        out = self.relu(out)
        return out
        # pass
        

    def set_param(self, kernel_1, bn1_weight, bn1_bias,
                  kernel_2, bn2_weight, bn2_bias):
        """Set the parameters of self using given arguments.

        Parameters of a Conv2d, BatchNorm2d, and Linear 
        are all given by attributes weight and bias.
        Note that you should wrap the arguments in nn.Parameter.

        Arguments (C denotes number of channels):
            kernel_1: a (C, C, 3, 3) tensor, kernels of the first conv layer.
            bn1_weight: if using layer norm, a (C, H, W) tensor; if using batch norm, a (C,) tensor.
            bn1_bias: if using layer norm, a (C, H, W) tensor; if using batch norm, a (C,) tensor.
            kernel_2: a (C, C, 3, 3) tensor, kernels of the second conv layer.
            bn2_weight: if using layer norm, a (C, H, W) tensor; if using batch norm, a (C,) tensor.
            bn2_bias: if using layer norm, a (C, H, W) tensor; if using batch norm, a (C,) tensor.
        """
        # pass
        self.conv1[0].weight = nn.Parameter(kernel_1)
        self.conv1[1].weight = nn.Parameter(bn1_weight)
        self.conv1[1].bias = nn.Parameter(bn1_bias)
        self.conv2[0].weight = nn.Parameter(kernel_2)
        self.conv2[1].weight = nn.Parameter(bn2_weight)
        self.conv2[1].bias = nn.Parameter(bn2_bias)



class ResNet(nn.Module):
    """A simplified ResNet."""

    def __init__(self, num_channels, height, width, use_silu=False, use_layernorm=False, num_classes=10):
        """Initialize a shallow ResNet.

        Arguments:
            num_channels: the number of output channels of the conv layer
                          before the building block, and also 
                          the number of channels of the building block.
            height: height of channel
            width: width of channel
            use_silu: if true, use SiLU, otherwise use ReLU
            use_layernorm: if true, use layer norm with [num_channels, (height+1)//2, (width+1)//2] features,
                           otherwise use batch norm with num_channels features
            num_classes: the number of output units.
        """
        super(ResNet, self).__init__()
        self.maxpool_kernel_size = 2
        self.use_layernorm = use_layernorm
        if use_layernorm:
            height = (height + 1) // self.maxpool_kernel_size
            width = (width + 1) // self.maxpool_kernel_size
        self.conv1 = nn.Sequential(
                        nn.Conv2d(1, num_channels, kernel_size=3, stride=2, padding=1, bias=False),
                        nn.BatchNorm2d(num_channels) if not use_layernorm else nn.LayerNorm([num_channels, height, width]),
                        nn.ReLU() if not use_silu else nn.SiLU())
        self.maxpool = nn.MaxPool2d(kernel_size=self.maxpool_kernel_size)
        self.block = Block(num_channels, height//2, width//2, use_silu, use_layernorm)
        self.adaptiveavgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(num_channels, num_classes) #fully connected layer

    def forward(self, x):
        """
        The input will have shape (N, 1, H, W),
        where N is the batch size, and H and W give the shape of each channel.

        The output should have shape (N, 10).
        """
        # pass
        out = self.conv1(x)
        out = self.maxpool(out)
        out = self.block(out)
        out = self.adaptiveavgpool(out)
        out = out.view(out.size(0), -1)  # flatten
        out = self.fc(out)
        return out

    def set_param(self, kernel_0, bn0_weight, bn0_bias,
                  kernel_1, bn1_weight, bn1_bias,
                  kernel_2, bn2_weight, bn2_bias,
                  fc_weight, fc_bias):
        """Set the parameters of self using given arguments.

        Parameters of a Conv2d, BatchNorm2d, and Linear 
        are all given by attributes weight and bias.
        Note that you should wrap the arguments in nn.Parameter.

        Arguments (C denotes number of channels):
            kernel_0: a (C, 1, 3, 3) tensor, kernels of the conv layer
                      before the building block.
            bn0_weight: if using layer norm, a (C, H, W) tensor, weight of the layer norm layer
                        before the building block.
                        if using batch norm, a (C,) tensor, weight of the batch norm layer
                        before the building block.
            bn0_bias: if using layer norm, a (C, H, W) tensor, bias of the layer norm layer
                      before the building block.
                      if using batch norm, a (C,) tensor, bias of the batch norm layer
                      before the building block.
            fc_weight: a (10, C) tensor
            fc_bias: a (10,) tensor
        See the docstring of Block.set_param() for the description
        of other arguments.
        """
        # pass
        self.conv1[0].weight = nn.Parameter(kernel_0)
        self.conv1[1].weight = nn.Parameter(bn0_weight)
        self.conv1[1].bias = nn.Parameter(bn0_bias)
        self.block.set_param(kernel_1, bn1_weight, bn1_bias,
                             kernel_2, bn2_weight, bn2_bias)
        self.fc.weight = nn.Parameter(fc_weight)
        self.fc.bias = nn.Parameter(fc_bias)


def fit_and_validate(net, optimizer, loss_func, train, val, n_epochs=30, batch_size=16):
    """
    @param net: the neural network
    @param optimizer: a optim.Optimizer used for some variant of stochastic gradient descent
    @param train: a torch.utils.data.Dataset
    @param val: a torch.utils.data.Dataset
    @param n_epochs: the number of epochs over which to do gradient descent
    @param batch_size: the number of samples to use in each batch of gradient descent
    @return train_epoch_loss, validation_epoch_loss: two arrays of length n_epochs+1
    """
    net.eval()
    train_dl = torch.utils.data.DataLoader(train, batch_size)
    val_dl = torch.utils.data.DataLoader(val, batch_size)
    
    train_epoch_loss = []
    val_epoch_loss = []
    
    with torch.no_grad():
        # Initial training loss
        losses, nums = zip(*[utils.loss_batch(net, loss_func, X, Y) for X, Y in train_dl])
        train_epoch_loss.append(np.sum(np.multiply(losses, nums)) / np.sum(nums))
        
        # Initial validation loss
        losses, nums = zip(*[utils.loss_batch(net, loss_func, X, Y) for X, Y in val_dl])
        val_epoch_loss.append(np.sum(np.multiply(losses, nums)) / np.sum(nums))
    
    for _ in range(n_epochs):
        net.train()
        for X, Y in train_dl:
            loss = loss_func(net(X), Y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        net.eval()
        with torch.no_grad():
            # Compute training loss
            losses, nums = zip(*[utils.loss_batch(net, loss_func, X, Y) for X, Y in train_dl])
            train_epoch_loss.append(np.sum(np.multiply(losses, nums)) / np.sum(nums))
            
            # Compute validation loss
            losses, nums = zip(*[utils.loss_batch(net, loss_func, X, Y) for X, Y in val_dl])
            val_epoch_loss.append(np.sum(np.multiply(losses, nums)) / np.sum(nums))
    
    return train_epoch_loss, val_epoch_loss

'''
Using fit and validate(), train a ResNet with 16 channels on the data given by hw3 utils.torch digits(), using the cross entropy loss and SGD with learning rate 0.005 and batch size 16, for 30 epochs. Plot the epochs vs training and validation cross entropy losses. Since there is some inconsistency due to random initialization, try 3 runs and have 3 plots. Repeat this for each combination of ReLU/SiLU and BatchNorm2d/LayerNorm, for a total of 12 plots. Include these 12 plots in your written submission. The following code plots the required graphs.
'''
train, val = utils.torch_digits()
n_epochs = 30
batch_size = 16
learning_rate = 0.005
num_channels = 16
activation_functions = [False, True]  # ReLU, SiLU
normalization_layers = [False, True]  # BatchNorm2d, LayerNorm
for use_silu in activation_functions:
    for use_layernorm in normalization_layers:
        for run in range(3):
            net = ResNet(num_channels=num_channels, height=8, width=8,
                         use_silu=use_silu, use_layernorm=use_layernorm, num_classes=10)
            optimizer = optim.SGD(net.parameters(), lr=learning_rate)
            loss_func = nn.CrossEntropyLoss()
            train_loss, val_loss = fit_and_validate(net, optimizer, loss_func,
                                                   train, val, n_epochs=n_epochs,
                                                   batch_size=batch_size)
            plt.figure()
            plt.plot(range(n_epochs + 1), train_loss, label='Training Loss')
            plt.plot(range(n_epochs + 1), val_loss, label='Validation Loss')
            plt.xlabel('Epochs')
            plt.ylabel('Cross Entropy Loss')
            plt.title(f'Run {run + 1} - ' +
                      ('SiLU' if use_silu else 'ReLU') + ' + ' +
                      ('LayerNorm' if use_layernorm else 'BatchNorm2d'))
            plt.legend()
            plt.show()
