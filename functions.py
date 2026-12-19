import numpy as np
from scipy.special import log_ndtr, ndtr

def log_sigmoid(m):
    return -np.logaddexp(0, -m)

def logistic_nll(y, A, x):
    return np.sum(np.logaddexp(0, A @ x) - y * (A @ x))

def logistic_nll_gradient(y, A, x):
    return A.T @ (1 / (1 + np.exp(-(A @ x))) - y)

def gd_ls(f, fp, y, A, x_init, ss_init=1.0, maxit=10000, tol=1e-15, alpha=1.0, beta=0.5):
    status = "maxit reached"
    x = x_init
    obj_hist = [f(y, A, x)]
    ss_hist = []
    for i in range(maxit):
        gradient = fp(y, A, x)
        t = ss_init
        while f(y, A, x - t * gradient) > obj_hist[-1] - (alpha / 2) * t * (gradient @ gradient):
            t *= beta
        x = x - t * gradient
        ss_hist.append(t)
        obj_hist.append(f(y, A, x))
        if abs(obj_hist[-1] - obj_hist[-2]) / abs(obj_hist[-2]) < tol:
            status = "converged"
            break
    return x, np.array(obj_hist), np.array(ss_hist), status

def pdf_over_cdf(m):
    return np.exp(-m**2 / 2 - log_ndtr(m)) / np.sqrt(2 * np.pi)

def probit_nll(y, A, x, lam):
    m = (2 * y - 1) * (A @ x)
    return -np.sum(log_ndtr(m)) + 0.5 * np.sum(lam * x**2)

def probit_gradient(y, A, x, lam):
    s = 2 * y - 1
    return -A.T @ (s * pdf_over_cdf(s * (A @ x))) + lam * x

def probit_hessian(y, A, x, lam):
    m = (2 * y - 1) * (A @ x)
    r = pdf_over_cdf(m)
    return A.T @ ((r * (r + m))[:, None] * A) + np.diag(lam)

def newton_probit(y, A, lam, maxit=100, tol=1e-6, alpha=0.5, beta=0.5):
    status = 'maxit reached'
    x = np.zeros(A.shape[1])
    obj_hist = [probit_nll(y, A, x, lam)]
    for i in range(maxit):
        gradient = probit_gradient(y, A, x, lam)
        if np.linalg.norm(gradient) < tol:
            status = 'converged'
            break
        d = np.linalg.solve(probit_hessian(y, A, x, lam), gradient)
        t = 1.0
        while probit_nll(y, A, x - t * d, lam) > obj_hist[-1] - alpha / 2 * t * (gradient @ d):
            t *= beta
        x = x - t * d
        obj_hist.append(probit_nll(y, A, x, lam))
    return x, np.array(obj_hist), status

def soft_threshold(z, threshold):
    return np.sign(z) * np.maximum(np.abs(z) - threshold, 0)

def prox_gd(f, fp, y, A, lam, L, maxit=50000, tol=1e-8):
    status = 'maxit reached'
    x = np.zeros(A.shape[1])
    obj_hist = [f(y, A, x)]
    for i in range(maxit):
        z = x - fp(y, A, x) / L
        x_new = np.append(z[0], soft_threshold(z[1:], lam / L))
        change = np.linalg.norm(x_new - x)
        x = x_new
        obj_hist.append(f(y, A, x) + lam * np.sum(np.abs(x[1:])))
        if change < tol * max(1, np.linalg.norm(x)):
            status = 'converged'
            break
    return x, np.array(obj_hist), status

def l1_logistic(y, A, lam):
    L = np.linalg.norm(A, 2)**2 / 4
    return prox_gd(logistic_nll, logistic_nll_gradient, y, A, lam, L)

def svm_dual(y, A, c, maxit=200000, tol=1e-6): # linear SVM dual
    status = 'maxit reached'
    B = (2 * y - 1)[:, None] * A
    L = np.linalg.norm(B, 2)**2
    lam = np.zeros(len(y))
    gap_hist = []
    for i in range(maxit):
        w = B.T @ lam
        margin = B @ w
        gap_hist.append(c * np.sum(np.maximum(1 - margin, 0)) + w @ w - np.sum(lam)) # duality gap
        if gap_hist[-1] < tol * max(1, np.sum(lam)):
            status = 'converged'
            break
        lam = np.clip(lam + (1 - margin) / L, 0, c)
    return B.T @ lam, lam, np.array(gap_hist), status

def truncrandn(mu, sigma, indic):
    mu, sigma, indic = np.broadcast_arrays(np.atleast_1d(mu), sigma, indic)
    sd = np.sqrt(sigma)
    side = np.where(indic == 1, 1, -1)
    a = -side * mu / sd
    rate = (a + np.sqrt(a**2 + 4)) / 2
    t = np.zeros(a.shape)
    draw = np.ones(a.shape, dtype=bool)
    while draw.any():
        candidate = a[draw] + np.random.exponential(1 / rate[draw])
        accept = np.exp(-(candidate - rate[draw])**2 / 2)
        reject = np.random.rand(len(candidate)) >= accept
        t[draw] = candidate
        draw[draw] = reject
    return mu + side * sd * t

def probit_gibbs(y, A, lam, iterations, beta):
    V = np.linalg.inv(A.T @ A + np.diag(lam))
    _, s, R = np.linalg.svd(V)
    root = np.sqrt(s)[:, None] * R
    beta_samples = np.zeros((iterations, A.shape[1]))
    for iteration in range(iterations):
        z = truncrandn(A @ beta, 1.0, y)
        beta = V @ A.T @ z + np.random.standard_normal(len(V)) @ root
        beta_samples[iteration] = beta
    return beta_samples

def laplace_logistic_mh(y, A, lam, iterations, beta, step):
    beta = beta.copy()
    samples = np.empty((iterations, len(beta)))
    margin = A @ beta
    sign = 2 * y - 1
    ll = -np.logaddexp(0, -sign * margin).sum()
    accepted = 0
    for i in range(iterations):
        for j in range(len(beta)):
            delta = step * np.random.randn()
            proposal = beta[j] + delta
            m = margin + A[:, j] * delta
            new_ll = -np.logaddexp(0, -sign * m).sum()
            ratio = new_ll - ll
            if j != 0:
                ratio -= lam * (abs(proposal) - abs(beta[j]))
            if np.log(np.random.rand()) < ratio:
                beta[j] = proposal
                margin, ll = m, new_ll
                accepted += 1
        samples[i] = beta
    return samples, accepted / samples.size