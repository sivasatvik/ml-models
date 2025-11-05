import torch
import sys
sys.path.append('../Utils')
import utils1 as utils
import matplotlib.pyplot as plt

def linear_gd(X, Y, lrate=0.01, num_iter=1000):
    '''
    Arguments:
        X (n x d FloatTensor): the feature matrix
        Y (n x 1 FloatTensor): the labels
        num_iter (int): iterations of gradient descent to perform

    Returns:
        (d + 1) x 1 FloatTensor: the parameters w
    '''
    n, d = X.shape
    X_tilde = torch.cat((torch.ones(n, 1), X), dim=1)  # (n x (d+1))
    w = torch.zeros(d + 1, 1)  # (d+1 x 1)
    for _ in range(num_iter):
        predictions = X_tilde @ w  # (n x 1)
        errors = predictions - Y  # (n x 1)
        # Gradient here is (1/n)(X'^T.(X'.w - Y))
        gradient = (X_tilde.t() @ errors) / n  # (d+1 x 1)
        w -= lrate * gradient  # Update weights
    return w

def linear_normal(X, Y):
    '''
    Arguments:
        X (n x d FloatTensor): the feature matrix
        Y (n x 1 FloatTensor): the labels

    Returns:
        (d + 1) x 1 FloatTensor: the parameters w
    '''
    n, d = X.shape
    X_tilde = torch.cat((torch.ones(n, 1), X), dim=1)  # (n x (d+1))
    # Normal equation: w = X^+ Y (X^+ is the Moore-Pensore inverse of X)
    w = torch.pinverse(X_tilde) @ Y  # (d+1 x 1)
    return w

def plot_linear():
    '''
        Returns:
            Figure: the figure plotted with matplotlib
    '''
    X, Y = utils.load_reg_data()
    w = linear_normal(X, Y)
    X_tilda = torch.cat((torch.ones(X.shape[0], 1), X), dim=1)
    plt.scatter(X.squeeze().numpy(), Y.squeeze().numpy(), color='blue', label='Data')
    plt.plot(X.squeeze().numpy(), (X_tilda @ w).squeeze().detach().numpy(), color='red', label='Linear Fit')
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.show()
    return plt.gcf()  # Return current figure

def linear_xor():
    '''
    Returns:
        n x 1 FloatTensor: the linear model's predictions on the XOR dataset
    '''
    X, Y = utils.load_xor_data()
    w_linear = linear_normal(X, Y)
    def pred_lin(Z):
        n = Z.shape[0]
        Z_tilde = torch.cat((torch.ones(n, 1), Z), dim=1)
        return Z_tilde @ w_linear
    utils.contour_plot(-1, +1, -1, +1, pred_lin, ngrid=100)
    return pred_lin(X)

plot_linear()
linear_xor()
