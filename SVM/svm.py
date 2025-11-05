import sys
sys.path.append('../Utils')
import utils2 as utils
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

def svm_solver(x_train, y_train, lr, num_iters,
               kernel=utils.poly(degree=1), c=None):
    '''
    Compute SVM dual variables via projected gradient descent.

    Arguments:
        x_train: 2D FloatTensor of shape (n, d). Stays on its current device; keep
                 all tensors created in this function on x_train.device and the same dtype.
        y_train: 1D FloatTensor of shape (n,), with values in {+1, -1}.
                 If you have shape (n, 1), squeeze to (n,) before calling.
        lr: float. Learning rate for gradient descent steps.
        num_iters: int. Number of gradient steps.
        kernel: callable kernel(x, y) -> scalar. Kernel protocol: accepts two
                1D tensors of shape (d,) (same device/dtype as x_train) and returns
                a scalar score (Python float or 0-dim/1-dim tensor). Default is
                the degree-1 polynomial: 1 + <x, y>.
        c: Optional[float]. Soft-margin box constraint C. If None, use hard-margin
           domain [0, ∞) for α; otherwise use [0, C].

    Returns:
        alpha: 1D FloatTensor of shape (n,), an (approximate) optimal dual solution.
               Return alpha.detach() to avoid holding autograd history.

    Device/dtype:
        Keep computations on x_train.device and dtype. For example, initialize
        alpha with `torch.zeros(n, device=x_train.device, dtype=x_train.dtype)`.

    Notes on projection:
        If you use `with torch.no_grad(): alpha.clamp_(min=0)` (or to [0, C] for
        soft-margin), remember to re-enable grads next iteration with
        `alpha.requires_grad_()`.
    '''
    n, d = x_train.shape
    # Initialize alpha here.
    # Make sure alpha has `requires_grad=True` to track gradients.
    # Put alpha on the same device and dtype as x_train.
    alpha = torch.zeros(n, device=x_train.device, dtype=x_train.dtype, requires_grad=True)
    for it in range(num_iters):
        # Compute the gradient of the dual objective w.r.t. alpha.
        K = torch.zeros((n, n), device=x_train.device, dtype=x_train.dtype)
        for i in range(n):
            for j in range(n):
                K[i, j] = kernel(x_train[i], x_train[j])
        # Dual objective: f(α) = 1^T α - 0.5 α^T (Y K Y) α
        # where Y is diag(y_train)
        Y = torch.diag(y_train)
        dual_obj = torch.sum(alpha) - 0.5 * alpha @ (Y @ K @ Y) @ alpha
        dual_obj = -dual_obj  # We minimize -f
        dual_obj.backward()
        # Take a gradient step on alpha.
        # alpha.grad now holds the gradient of -f w.r.t. alpha.
        # Use lr (learning rate) to scale the step.
        # We can do the step in-place within a torch.no_grad() block:
        with torch.no_grad():
            alpha -= lr * alpha.grad
            if c is None:
                alpha.clamp_(min=0)
            else:
                alpha.clamp_(0, c)
        # Remember to zero out the gradient after the step!
        alpha.grad.zero_()
        # If you did the step in-place within torch.no_grad(), you need to
        # re-enable gradients for alpha next iteration:
        alpha.requires_grad_(True)
        # Note: we can implement the gradient step and projection
        # using torch.autograd.grad instead of alpha.backward()
        # grad, = torch.autograd.grad( ... , create_graph=True)  # if we need higher-order derivatives
        # grad, = torch.autograd.grad( ... )  # otherwise
        # Perform a gradient step on alpha using the learning rate lr.
        # Then project alpha back to the feasible domain (nonnegative orthant or [0, C]^n box).
    return alpha.detach()

def svm_predictor(alpha, x_train, y_train, x_test,
                  kernel=utils.poly(degree=1)):
    '''
    Predict kernel SVM scores on x_test using dual variables.

    Arguments:
        alpha: 1D FloatTensor of shape (n,), the (approximate) optimal dual solution.
        x_train: 2D FloatTensor of shape (n, d), the training set.
        y_train: 1D FloatTensor of shape (n,), labels in {+1, -1}.
        x_test: 2D FloatTensor of shape (m, d), the test set.
        kernel: callable kernel(x, y) -> scalar. Protocol: accepts two 1D tensors of
                shape (d,) on the same device/dtype as x_train and returns a scalar.
                Default is 1 + <x, y>.

    Return:
        1D FloatTensor of shape (m,), the SVM scores on x_test. You may take sign for labels.

    Device/dtype:
        Keep all tensors on x_train.device and the same dtype to avoid device/dtype mismatch.
    '''
    n, d = x_train.shape
    m, _ = x_test.shape
    # Compute the SVM scores on x_test.
    # The SVM prediction function is:
    # f(x) = sum_i α_i y_i K(x_i, x) for any x
    # where (x_i, y_i) are the training points/labels.
    # We want to compute f(x) for each row x of x_test.
    scores = torch.zeros(m, device=x_train.device, dtype=x_train.dtype)
    for j in range(m):
        for i in range(n):
            scores[j] += alpha[i] * y_train[i] * kernel(x_train[i], x_test[j])
    return scores


for kernel in [utils.poly(2),
               utils.rbf(1),
               utils.rbf(2),
               utils.rbf(4)]:
    xtrain, ytrain = utils.xor_data()
    alpha = svm_solver(xtrain, ytrain, lr=0.1, num_iters=10000, kernel=kernel)
    def predfxn(x): return svm_predictor(alpha, xtrain, ytrain, x, kernel)
    utils.svm_contour(predfxn, xmin=-5, xmax=5, ymin=-5, ymax=5)
