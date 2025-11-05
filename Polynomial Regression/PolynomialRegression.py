import torch
import sys
sys.path.append('../Utils')
import utils1 as utils
import matplotlib.pyplot as plt


def poly_expand(X):
    '''
    Arguments:
        X (n x d FloatTensor): the feature matrix

    Returns:
        n x (1 + d + d * (d + 1) / 2) FloatTensor: the expanded feature matrix
            (the first column should be all ones, the next d columns should be
            the original features, and the remaining columns should be the
            pairwise products of the original features in the order specified
            in the assignment)
    '''
    n, d = X.shape
    output = [torch.ones(n, 1), X]
    for i in range(d):
        for j in range(i, d):
            output.append((X[:, i] * X[:, j]).unsqueeze(1))
    return torch.cat(output, dim=1)

def poly_gd(X, Y, lrate=0.01, num_iter=1000):
    '''
    Arguments:
        X (n x d FloatTensor): the feature matrix
        Y (n x 1 FloatTensor): the labels
        lrate (float): the learning rate
        num_iter (int): number of iterations of gradient descent to perform

    Returns:
        (1 + d + d * (d + 1) / 2) x 1 FloatTensor: the parameters w
    '''
    X_poly = poly_expand(X)
    w = torch.zeros(X_poly.shape[1], 1)  # (m x 1), m = 1 + d + d*(d+1)/2
    n = X_poly.shape[0]
    for _ in range(num_iter):
        predictions = X_poly @ w  # (n x 1)
        errors = predictions - Y  # (n x 1)
        # Gradient here is (1/n)(X_poly^T.(X_poly.w - Y))
        gradient = (X_poly.t() @ errors) / n  # (m x 1)
        w -= lrate * gradient  # Update weights
    return w

def poly_normal(X,Y):
    '''
    Arguments:
        X (n x d FloatTensor): the feature matrix
        Y (n x 1 FloatTensor): the labels

    Returns:
        (1 + d + d * (d + 1) / 2) x 1 FloatTensor: the parameters w
    '''
    X_poly = poly_expand(X)
    # Normal equation: w = X^+ Y (X^+ is the Moore-Pensore inverse of X)
    w = torch.pinverse(X_poly) @ Y  # (m x 1), m = 1 + d + d*(d+1)/2
    return w

def plot_poly():
    '''
    Returns:
        Figure: the figure plotted with matplotlib
    '''
    X, Y = utils.load_reg_data()
    w = poly_normal(X, Y)
    X_poly = poly_expand(X)
    plt.scatter(X.squeeze().numpy(), Y.squeeze().numpy(), color='blue', label='Data')
    plt.plot(X.squeeze().numpy(), (X_poly @ w).squeeze().detach().numpy(), color='red', label='Polynomial Fit')
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.show()
    return plt.gcf()  # Return current figure

def poly_xor():
    '''
    Returns:
        n x 1 FloatTensor: the polynomial model's predictions on the XOR dataset
    '''
    X, Y = utils.load_xor_data()
    w_poly = poly_normal(X, Y)
    def pred_poly(Z):
        Z_poly = poly_expand(Z)
        return Z_poly @ w_poly
    utils.contour_plot(-1, +1, -1, +1, pred_poly, ngrid=100)
    return pred_poly(X)

plot_poly()
poly_xor()