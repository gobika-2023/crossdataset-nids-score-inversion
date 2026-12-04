"""Extra baselines: joint (source + oversampled k target flows) and finetune_lowlr (lr 1e-4, 30 epochs, all layers).
Reuses helpers from run_adaptation_study.py.   python -m scripts.run_adaptation_extra --seeds 13 17 23 31 42"""
import sys
_src = open("scripts/run_adaptation_study.py").read().split("cache = {n: load")[0]
exec(compile(_src, "run_adaptation_study_header", "exec"))
cache = {n: load(n) for n in ["unsw", "cicids"]}; res = []; out = Path("outputs/results/adaptation_extra.json")
for direction in a.directions:
    src, tgt = direction.split(">"); S, T = cache[src], cache[tgt]
    Xte_t = to_source_space(T["Xte"], T["scaler"], S["scaler"]); yte_t = T["yte"]
    for seed in a.seeds:
        rng = np.random.RandomState(seed)
        idx = np.sort(rng.choice(len(S["ytr"]), min(a.train_rows, len(S["ytr"])), replace=False)); Xs, ys = np.asarray(S["Xtr"][idx]), S["ytr"][idx]
        tp = rng.permutation(len(T["ytr"]))[: max(a.ks)]; Xk_all = to_source_space(np.asarray(T["Xtr"][np.sort(tp)]), T["scaler"], S["scaler"]); yk_all = T["ytr"][np.sort(tp)]
        sh = rng.permutation(len(yk_all)); Xk_all, yk_all = Xk_all[sh], yk_all[sh]
        torch.manual_seed(seed); m0 = fit(make_model(43), Xs, ys, a.epochs, 2e-3, 1024, val=(S["Xva"], S["yva"]))
        for k in a.ks:
            Xk, yk = Xk_all[:k], yk_all[:k]; bs = int(min(256, max(16, k // 8))); allc = list(range(43))
            m = copy.deepcopy(m0); fit(m, Xk, yk, 30, 1e-4, bs)
            res.append(dict(direction=direction, seed=seed, method="finetune_lowlr", k=k, **evaluate(m, allc, Xte_t, yte_t, Xk, yk)))
            rep = max(1, int(round(0.1 * len(Xs) / k)))
            Xj = np.concatenate([Xs] + [Xk] * rep); yj = np.concatenate([ys] + [yk] * rep)
            torch.manual_seed(seed); m = fit(make_model(43), Xj, yj, a.epochs, 2e-3, 1024)
            res.append(dict(direction=direction, seed=seed, method="joint", k=k, **evaluate(m, allc, Xte_t, yte_t, Xk, yk)))
            print(direction, seed, k, "lowlr AUC %.3f | joint AUC %.3f" % (res[-2]["roc_auc"], res[-1]["roc_auc"]), flush=True)
            json.dump(res, open(out, "w"), indent=1)
import collections
G = collections.defaultdict(list)
for r in res: G[(r["direction"], r["method"], r["k"])].append(r)
for key in sorted(G): v = G[key]; print(key, "AUC %.3f PR %.3f F1thr %.3f n=%d" % (np.mean([x["roc_auc"] for x in v]), np.mean([x["pr_auc"] for x in v]), np.mean([x["f1_thr"] for x in v]), len(v)))
