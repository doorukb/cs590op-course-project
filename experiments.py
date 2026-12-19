import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.special import log_ndtr, ndtr
from clean_dataset import *
from functions import *
seed=0

def held_out(method, X, y, folds, lam, T=10000):
    margins = [None] * len(y)
    for train, test in folds:
        X_tr, X_te = standardize(X[train], X[test])
        A_tr, y_tr = add_intercept(X_tr), y[train]
        if method == "Base rate":
            draws = np.zeros((1, len(lam)))
            draws[0, 0] = np.log(y_tr.mean() / (1 - y_tr.mean()))
        elif method == "SVM":
            draws = svm_dual(y_tr, A_tr, 1.0)[0][None]
        elif method in ["MAP", "Posterior"]:
            draws = newton_probit(y_tr, A_tr, lam)[0][None]
            if method == "Posterior":
                draws = probit_gibbs(y_tr, A_tr, lam, T, draws[0])[T // 5:]
        else:
            draws = l1_logistic(y_tr, A_tr, 1.0)[0][None]
            if method == "Laplace posterior":
                draws = laplace_logistic_mh(y_tr, A_tr, 1.0, T, draws[0], 2.0)[0][T // 5:]
        for i, margin in zip(test, add_intercept(X_te) @ draws.T):
            margins[i] = margin
    margins = np.array(margins)
    log_link = log_ndtr if method in ["MAP", "Posterior"] else log_sigmoid
    p = np.exp(log_link(margins)).mean(axis=1)
    nll = np.log(margins.shape[1]) - np.logaddexp.reduce(log_link((2 * y - 1)[:, None] * margins), axis=1)
    return margins, p, nll

def rates(y, p):
    correct = (p > 0.5) == y
    return np.array([correct.mean(), correct[y == 1].mean(), correct[y == 0].mean()])

def interval(margins):
    return np.percentile(ndtr(margins), [5, 95], axis=1)

def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=200)
    plt.close()

Path("figures").mkdir(exist_ok=True)
X_rec, y_rec, pid, names = load_recordings()
X_rec = log_transform(X_rec, names)
X_per, y_per, _ = aggregate_by_person(X_rec, y_rec, pid)
A = add_intercept(standardize(X_per, X_per)[0])
n, N = A.shape
lam = np.r_[0.01, np.ones(N - 1)]

share = between_person_share(X_rec, pid)
print("between-person share min/mean/max :", share.min(), share.mean(), share.max())
print("pairs with |r| > 0.9 :", np.sum(np.triu(np.abs(np.corrcoef(A[:, 1:].T)), 1) > 0.9))
print("condition number of X^T X :", np.linalg.cond(A[:, 1:].T @ A[:, 1:]))
for maxit in [10, 100, 1000, 10000]:
    beta, obj, _, _ = gd_ls(logistic_nll, logistic_nll_gradient, y_per, A, np.zeros(N), maxit=maxit)
    print("no prior, iterations :", maxit, " ||beta|| :", np.linalg.norm(beta), " NLL :", obj[-1])

beta_map, obj, status = newton_probit(y_per, A, lam)
print("Newton :", status, " iterations :", len(obj) - 1)
beta_l1, obj, status = l1_logistic(y_per, A, 1.0)
kept = beta_l1[1:] != 0
print("proximal gradient :", status, " iterations :", len(obj) - 1, " kept :", np.array(names)[kept])
_, _, gap, status = svm_dual(y_per, A, 1.0)
print("SVM dual :", status, " iterations :", len(gap) - 1)

np.random.seed(seed)
chain = probit_gibbs(y_per, A, lam, 20000, np.zeros(N))
far = probit_gibbs(y_per, A, lam, 3000, np.full(N, 5.0))
posterior = chain[2000:]
beta_mean = posterior.mean(axis=0)
print("||MAP||, ||posterior mean|| :", np.linalg.norm(beta_map), np.linalg.norm(beta_mean))
print("short vs. long run, max difference :", np.max(np.abs(chain[500:2000].mean(axis=0) - beta_mean)))

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4))
left.plot(chain[:3000, 0], lw=0.7, label="start at 0")
left.plot(far[:, 0], lw=0.7, label="start at 5")
left.axvline(2000, color="black", ls="--", label="end of burn-in")
left.set(xlabel="iteration", ylabel="intercept")
left.legend()
right.hist(posterior[:, 0], bins=40, density=True, alpha=0.6, label="posterior")
right.axvline(beta_map[0], color="red", ls="--", label="MAP")
right.axvline(beta_mean[0], color="black", label="posterior mean")
right.set(xlabel="intercept", ylabel="density")
right.legend()
save("gibbs_intercept")

methods = ["Base rate", "MAP", "Posterior", "L1 MAP", "Laplace posterior", "SVM"]
folds = list(loo_folds(n))
k = np.array([n, y_per.sum(), n - y_per.sum()])
margins, p, nll = {}, {}, {}
print("\nMethod              Accuracy       Sensitivity    Specificity    Test NLL (worst)")
for m in methods:
    np.random.seed(seed)
    margins[m], p[m], nll[m] = held_out(m, X_per, y_per, folds, lam)
    r = rates(y_per, p[m])
    row = [f"{a:.2f} ± {s:.2f}" for a, s in zip(r, np.sqrt(r * (1 - r) / k))]
    if m != "SVM":
        row.append(f"{nll[m].mean():.2f} ± {nll[m].std() / np.sqrt(n):.2f} ({nll[m].max():.2f})")
    print(f"{m:<20}" + "    ".join(row))

for a, b in [("MAP", "Posterior"), ("L1 MAP", "Laplace posterior")]:
    gap = nll[a] - nll[b]
    print(a, "vs.", b, ": different decisions", np.sum((p[a] > 0.5) != (p[b] > 0.5)),
          f" NLL gap {gap.mean():.2f} ± {gap.std() / np.sqrt(n):.2f}")

order, x = np.argsort(p["Posterior"]), np.arange(1, n + 1)
low, high = interval(margins["Posterior"])
plt.figure(figsize=(10, 4))
plt.axhline(0.5, color="gray", ls="--", lw=1)
for group, label, color in [(0, "Healthy", "blue"), (1, "PD", "red")]:
    mask = y_per[order] == group
    i = order[mask]
    plt.vlines(x[mask], low[i], high[i], color=color, lw=2, alpha=0.6)
    plt.scatter(x[mask], p["Posterior"][i], color=color, marker="D", s=30, label=label + ", posterior mean")
plt.scatter(x + 0.2, p["MAP"][order], color="black", s=16, label="MAP")
plt.xlabel("held-out person, ranked by posterior mean")
plt.ylabel("probability of PD")
plt.legend(loc="lower right")
save("per_person_predictions")

print("\nown errors caught when 4, 8, 12, 16 people are referred")
for m in methods[1:]:
    votes = np.mean(margins[m] > 0, axis=1)
    score = np.minimum(votes, 1 - votes) if "posterior" in m.lower() else -np.abs(margins[m][:, 0])
    wrong = ((p[m] > 0.5) != y_per)[np.argsort(-score, kind="stable")]
    print(f"{m:<20}", [int(wrong[:j].sum()) for j in [4, 8, 12, 16]], "of", wrong.sum())

np.random.seed(seed)
for step in [0.05, 2, 5]:
    print("MH step, acceptance :", step, laplace_logistic_mh(y_per, A, 1.0, 3000, beta_l1, step)[1])
np.random.seed(seed)
laplace = laplace_logistic_mh(y_per, A, 1.0, 20000, beta_l1, 2.0)[0][2000:]
print("short vs. long run, max difference :", np.max(np.abs(laplace[:4000].mean(axis=0) - laplace.mean(axis=0))))
i, j = names.index("spread1") + 1, names.index("PPE") + 1
for label, c in [("intercept", 0), ("spread1", i), ("PPE", j)]:
    print(label, "MAP, posterior mean, std, 5%, 95% :", beta_l1[c], laplace[:, c].mean(), laplace[:, c].std(),
          np.percentile(laplace[:, c], [5, 95]))
print("spread1/PPE correlation, features and draws :", np.corrcoef(A[:, i], A[:, j])[0, 1],
      np.corrcoef(laplace[:, i], laplace[:, j])[0, 1])
near = np.mean(np.abs(laplace[:, 1:]) < 0.1, axis=0)
print("draws near zero, kept and dropped features :", near[kept].mean(), near[~kept].mean())

plt.figure(figsize=(4.8, 4))
plt.scatter(laplace[:, i], laplace[:, j], s=5, alpha=0.1)
plt.scatter(beta_l1[i], beta_l1[j], marker="*", s=220, color="red", label="L1 MAP")
plt.axhline(0, color="gray", ls="--", lw=1)
plt.xlabel("spread1 coefficient")
plt.ylabel("PPE coefficient")
plt.legend()
save("laplace_pair")

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.6, 1]})
four = ["MAP", "Posterior", "L1 MAP", "SVM"]
np.random.seed(seed)
for split, split_folds, offset in [("Random recordings", list(random_row_folds(len(y_rec))), -0.19),
                                   ("Grouped by person", list(group_folds(pid)), 0.19)]:
    table = np.array([rates(y_rec, held_out(m, X_rec, y_rec, split_folds, lam, T=5000)[1]) for m in four])
    print("\n" + split + " : accuracy, sensitivity, specificity")
    for m, r in zip(four, table):
        print(f"{m:<20}", np.round(r, 2))
    left.bar_label(left.bar(np.arange(4) + offset, table[:, 0], 0.36, label=split), fmt="%.2f")
left.axhline(y_rec.mean(), color="black", ls="--", lw=1, label="Always PD")
left.set(xticks=np.arange(4), xticklabels=four, ylim=(0, 1.15), ylabel="recording accuracy")
left.legend(loc="upper center", ncol=3)

np.random.seed(seed)
X_tr, X_te = standardize(X_rec, X_per)
posterior_rec = probit_gibbs(y_rec, add_intercept(X_tr), lam, 20000, np.zeros(N))[2000:]
width_per, width_rec = [np.ptp(interval(B @ draws.T), axis=0)
                        for B, draws in [(A, posterior), (add_intercept(X_te), posterior_rec)]]
print("\nmedian 90% width, person and recording level :", np.median(width_per), np.median(width_rec))
print("narrower at recording level :", np.sum(width_rec < width_per), "of", n)
right.plot([0, 1], [0, 1], "--", color="gray", lw=1)
right.scatter(width_per, width_rec, alpha=0.8)
right.set(aspect="equal", xlabel="90% interval width, person-level fit", ylabel="recording-level fit")
save("pseudo_replication")

variances, results = [0.01, 0.1, 1, 10, 100], []
print("\nvariance : MAP accuracy, NLL | posterior accuracy, NLL | median 90% width | ||MAP||")
for v in variances:
    np.random.seed(seed)
    lam_v = np.r_[0.01, np.full(N - 1, 1 / v)]
    _, p_map, nll_map = held_out("MAP", X_per, y_per, folds, lam_v)
    margins_v, p_post, nll_post = held_out("Posterior", X_per, y_per, folds, lam_v, T=5000)
    results.append([rates(y_per, p_map)[0], nll_map.mean(), rates(y_per, p_post)[0], nll_post.mean(),
                    np.median(np.ptp(interval(margins_v), axis=0)),
                    np.linalg.norm(newton_probit(y_per, A, lam_v)[0])])
    print(v, ":", np.round(results[-1], 3))
results = np.array(results)

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4))
left.plot(variances, results[:, 1], "o-", label="MAP")
left.plot(variances, results[:, 3], "s--", label="Posterior")
left.axhline(nll["Base rate"].mean(), color="black", ls=":", label="Base rate")
left.set(xscale="log", xlabel="prior variance σ²", ylabel="test NLL")
left.legend()
right.plot(variances, results[:, 4], "s--", color="C1")
right.set(xscale="log", xlabel="prior variance σ²", ylabel="median 90% interval width")
save("prior_sensitivity")