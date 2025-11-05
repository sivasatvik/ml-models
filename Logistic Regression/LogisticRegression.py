import torch
import sys
sys.path.append('../Utils')
import utils1 as utils
import matplotlib.pyplot as plt
sys.path.append("../Linear Regression")
import LinearRegression as lr


def logistic(X, Y, lrate=.01, num_iter=1000):
    '''
    Arguments:
        X (n x d FloatTensor): the feature matrix
        Y (n x 1 FloatTensor): the labels (use ±1 labels)
        lrate (float): learning rate for gradient descent
        num_iter (int): number of GD iterations

    Implementation guidance:
        - Prepend a column of ones to X to form X_tilde of shape (n x (d+1)).
        - Keep vector/matrix shapes consistent: X_tilde @ w -> (n x 1), w -> ((d+1) x 1), Y -> (n x 1).
        - Use fully vectorized math; do not loop over examples.
        - Average the gradient over examples (divide by n), do not sum.
        - Use torch.sigmoid for clarity; for numerical stability of the loss, consider
          torch.special.softplus(-Y * (X_tilde @ w)) (i.e., log(1+exp(.))) or torch.logaddexp(0, -Y * (X_tilde @ w)).

    Returns:
        (d + 1) x 1 FloatTensor: the parameters w (bias first)
    '''
    n, d = X.shape
    X_tilde = torch.cat((torch.ones(n, 1), X), dim=1)  # (n x (d+1))
    w = torch.zeros(d + 1, 1)  # (d+1 x 1)
    for _ in range(num_iter):
        # logit = X'.w
        logits = X_tilde @ w  # (n x 1)
        # Gradient: -Y * X' * sigmoid(-Y * logits), averaged over n
        grad = -(Y * X_tilde * torch.sigmoid(-Y * logits)).mean(dim=0, keepdim=True).t()  # (d+1 x 1)
        w -= lrate * grad
    return w

def logistic_vs_ols():
    '''
    Returns:
        Figure: the figure plotted with matplotlib
    '''
    X, Y = utils.load_logistic_data()
    w_logistic = logistic(X, Y, num_iter=100000)
    w_ols = lr.linear_gd(X, Y, num_iter=100000)
    # Plot decision boundaries
    plt.scatter(X[:, 0].numpy(), X[:, 1].numpy(), c=Y.squeeze().numpy())
    xx = torch.linspace(X[:, 0].min()-1, X[:, 0].max()+1, 100)
    w0, w1, w2 = w_logistic.squeeze()
    plt.plot(xx, -(w0 + w1 * xx) / w2, label='Logistic')
    w0, w1, w2 = w_ols.squeeze()
    plt.plot(xx, -(w0 + w1 * xx) / w2, label="Least Squares")
    plt.legend(loc='upper left')
    plt.show()
    return plt.gcf()  # Return current figure

logistic_vs_ols()