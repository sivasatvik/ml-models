import torch
import numpy as np
import matplotlib.pyplot as plt
from os import listdir
import re
from PIL import Image
from torchvision import transforms

''' Start SVM helpers '''
def svm_contour(pred_fxn, xmin=-5, xmax=5, ymin=-5, ymax=5, ngrid=33):
    '''
    Produce a contour plot for a 2D prediction/score function.

    Arguments (signature preserved for compatibility):
        pred_fxn: callable mapping an (n x d) float tensor to predictions/scores.
                  Called on a grid of 2D points; may return shape (n,) or (n,1).
        xmin, xmax, ymin, ymax: plot bounds.
        ngrid: number of grid points per axis (granularity).

    Behavior: draws contour lines on the current matplotlib axes and calls
    plt.show() (no return value retained, to avoid breaking reference code).
    '''
    # Build grid with xy indexing for intuitive orientation
    xgrid = torch.linspace(xmin, xmax, ngrid)
    ygrid = torch.linspace(ymin, ymax, ngrid)
    try:
        xx, yy = torch.meshgrid(xgrid, ygrid, indexing='xy')
    except TypeError:
        # Older PyTorch versions
        xx, yy = torch.meshgrid(xgrid, ygrid)

    # Stack grid into (ngrid*ngrid, 2) feature tensor
    features = torch.dstack((xx, yy)).reshape(-1, 2)

    # Evaluate prediction function without tracking gradients
    with torch.no_grad():
        pred = pred_fxn(features)

    # Normalize to a 2D field matching grid shape
    if isinstance(pred, torch.Tensor):
        zz = pred.reshape(-1).reshape(xx.shape)
    else:
        zz = torch.as_tensor(pred).reshape(xx.shape)

    # Plot contour lines with labels
    ax = plt.gca()
    C = ax.contour(xx.cpu().numpy(), yy.cpu().numpy(), zz.cpu().numpy(),
                   cmap='coolwarm')
    ax.clabel(C)
    plt.show()



def poly_implementation(x, y, degree):
    assert x.size() == y.size(), 'The dimensions of inputs do not match!'
    with torch.no_grad():
        return (1 + (x * y).sum()).pow(degree)

def poly(degree):
    return lambda x, y: poly_implementation(x, y, degree)

def rbf_implementation(x, y, sigma):
    assert x.size() == y.size(), 'The dimensions of inputs do not match!'
    with torch.no_grad():
        return (-(x - y).norm().pow(2) / 2 / sigma / sigma).exp()

def rbf(sigma):
    return lambda x, y: rbf_implementation(x, y, sigma)

def xor_data():
    x = torch.tensor([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=torch.float)
    y = torch.tensor([1, -1, 1, -1], dtype=torch.float)
    return x, y

''' End SVM Helpers '''

