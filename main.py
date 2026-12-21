from pathlib import Path
import time
import warnings

import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pretty_midi
import sklearn.base
import sklearn.ensemble
import sklearn.linear_model
import sklearn.metrics
import sklearn.model_selection
import sklearn.neural_network
import sklearn.preprocessing

# Switches: set to True to turn each step back on
REMOVE_DUPLICATES = True
CROSS_VALIDATION = True
OVERSAMPLING = True

# Every experiment is repeated with seeds 0, 1, ..., N_TRIALS - 1; results are the mean and standard deviation across trials
N_TRIALS = 5

COMPOSITION_FEATURES = {
    'chord_rate':   'chord rate',
    'mean_chord':   'mean chord size',
    'note_density': 'notes per quarter',
    'pitch_range':  'pitch range',
    'pitch_sd':     'pitch spread',
    'dur_median':   'median duration',
    'ioi_median':   'median inter-onset',
    'step':         'stepwise motion',
    'leap':         'leap rate',
    'iv_sd':        'interval spread',
    'H_pc':         'pitch-class entropy',
    'key_corr':     'key confidence',
}

# Krumhansl-Kessler key profiles for C major / C minor, rotated to all 24 keys
MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
KEY_PROFILES = np.array([np.roll(p, t) for p in (MAJOR_PROFILE, MINOR_PROFILE) for t in range(12)])

GROUP_TOLERANCE = 0.03


def key_confidence(pitch_class_hist: np.ndarray) -> float:
    """Best correlation with any of the 24 major/minor key profiles (Krumhansl-Schmuckler)."""
    return np.nanmax(np.corrcoef(pitch_class_hist, KEY_PROFILES)[0, 1:])


def group_notes(notes: list) -> list[list]:
    """Group notes that start within GROUP_TOLERANCE seconds of each other."""
    groups = [[notes[0]]]
    for note in notes[1:]:
        if note.start - groups[-1][0].start <= GROUP_TOLERANCE:
            groups[-1].append(note)
        else:
            groups.append([note])
    return groups


def extract_features(mid_path: Path) -> dict[str, float]:
    midi = pretty_midi.PrettyMIDI(str(mid_path))

    notes = [n for inst in midi.instruments if not inst.is_drum for n in inst.notes]
    notes.sort(key=lambda n: (n.start, n.pitch))
    groups = group_notes(notes) if notes else []
    if len(groups) < 2:
        raise ValueError("fewer than 2 onsets")

    def quarters(seconds: float) -> float:
        return midi.time_to_tick(seconds) / midi.resolution

    pitches = np.array([n.pitch for n in notes])
    chord_sizes = [len(g) for g in groups if len(g) > 1]

    # Melody = top note of each group
    intervals = np.diff([g[-1].pitch for g in groups])
    abs_iv = np.abs(intervals)

    pc_hist = midi.get_pitch_class_histogram(use_duration=True, normalize=True)
    pc_nonzero = pc_hist[pc_hist > 0]

    return {
        'chord_rate':   len(chord_sizes) / len(groups),
        'mean_chord':   np.mean(chord_sizes) if chord_sizes else 1.0,
        'note_density': len(notes) / quarters(midi.get_end_time()),
        'pitch_range':  pitches.max() - pitches.min(),
        'pitch_sd':     pitches.std(),
        'dur_median':   np.median([quarters(n.end) - quarters(n.start) for n in notes]),
        'ioi_median':   np.median(np.diff([quarters(g[0].start) for g in groups])),
        'step':         np.mean((abs_iv >= 1) & (abs_iv <= 2)),
        'leap':         np.mean(abs_iv >= 3),
        'iv_sd':        intervals.std(),
        'H_pc':         -np.sum(pc_nonzero * np.log2(pc_nonzero)),
        'key_corr':     key_confidence(pc_hist),
    }


def load_dataset(path: Path, min_files: int = 5):
    """Features and integer labels for every MIDI file; the folder name is the composer."""
    x, y = [], []
    skipped = 0
    for mid_file in sorted(p for p in path.rglob("*") if p.suffix.lower() in (".mid", ".midi")):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                features = extract_features(mid_file)
        except Exception as e:  # some files are corrupt
            print(f"Skipping {mid_file.relative_to(path)}: {e!r}")
            skipped += 1
            continue
        x.append([features[k] for k in COMPOSITION_FEATURES])
        y.append(mid_file.parent.name)
    x = np.array(x, dtype=float)
    y = np.array(y)

    if REMOVE_DUPLICATES:
        # Pieces with identical features are the same music saved twice
        _, first = np.unique(x.round(6), axis=0, return_index=True)
        first = np.sort(first)
        print(f"Removed {len(x) - len(first)} duplicate files")
        x, y = x[first], y[first]

    composers, counts = np.unique(y, return_counts=True)
    print(f"Loaded {len(x)} files ({skipped} skipped), {x.shape[1]} features:")
    print("  " + ", ".join(COMPOSITION_FEATURES.values()))
    for composer, count in zip(composers, counts):
        print(f"  {composer}: {count}")

    too_few = composers[counts < min_files]
    if len(too_few):
        print(f"Dropping composers with fewer than {min_files} files: {too_few.tolist()}")
        keep = ~np.isin(y, too_few)
        x, y = x[keep], y[keep]

    # Integer labels (MLPClassifier's early stopping fails on string labels in sklearn 1.6)
    composers, y = np.unique(y, return_inverse=True)
    return x, y, composers


def oversample(x, y, rng):
    """Repeat random pieces from each composer until it has as many as the largest composer."""
    n_max = np.bincount(y).max()
    idx = np.concatenate([
        np.concatenate([members, rng.choice(members, n_max - len(members))])
        for members in (np.where(y == c)[0] for c in np.unique(y))
    ])
    return x[idx], y[idx]


def evaluate(model, x, y, score, n_splits=5):
    """Run N_TRIALS trials of the model, each with its own random seed.

    Returns the mean and standard deviation across trials of the training and testing score and the
    training and testing balanced accuracy (the measure shared by all models), the training time per
    fit, and the true labels and predictions for the test pieces of every trial.
    """
    trials = [run_trial(model, x, y, score, seed, n_splits) for seed in range(N_TRIALS)]
    result = {}
    for key in ("train", "test", "train_balanced_accuracy", "balanced_accuracy"):
        values = [t[key] for t in trials]
        result[key] = np.mean(values)
        result[f"{key}_std"] = np.std(values, ddof=1) if N_TRIALS > 1 else 0.0
    result["fit_time"] = np.mean([t["fit_time"] for t in trials])
    result["y_true"] = np.concatenate([t["y_true"] for t in trials])
    result["y_pred"] = np.concatenate([t["y_pred"] for t in trials])
    return result


def run_trial(model, x, y, score, seed, n_splits):
    """One trial: train and test the model, using cross-validation and oversampling if switched on."""
    model = sklearn.base.clone(model)  # fresh, unfitted copy
    if "random_state" in model.get_params():
        model.set_params(random_state=seed)
    if CROSS_VALIDATION:
        cv = sklearn.model_selection.StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = cv.split(x, y)
    else:
        splits = [sklearn.model_selection.train_test_split(
            np.arange(len(y)), test_size=0.2, shuffle=True, stratify=y, random_state=seed)]
    rng = np.random.default_rng(seed)
    train_scores, test_scores, train_balanced, balanced, fit_times, y_true, y_pred = [], [], [], [], [], [], []
    for train_idx, test_idx in splits:
        x_fit, y_fit = x[train_idx], y[train_idx]
        if OVERSAMPLING:
            x_fit, y_fit = oversample(x_fit, y_fit, rng)
        scaler = sklearn.preprocessing.StandardScaler().fit(x_fit)
        start = time.perf_counter()
        model.fit(scaler.transform(x_fit), y_fit)
        fit_times.append(time.perf_counter() - start)
        x_train, x_test = scaler.transform(x[train_idx]), scaler.transform(x[test_idx])
        train_scores.append(score(model, x_train, y[train_idx]))
        test_scores.append(score(model, x_test, y[test_idx]))
        y_true.append(y[test_idx])
        y_pred.append(model.predict(x_test))
        balanced.append(sklearn.metrics.balanced_accuracy_score(y_true[-1], y_pred[-1]))
        train_balanced.append(sklearn.metrics.balanced_accuracy_score(y[train_idx], model.predict(x_train)))
    return {
        "train": np.mean(train_scores),
        "test": np.mean(test_scores),
        "train_balanced_accuracy": np.mean(train_balanced),
        "balanced_accuracy": np.mean(balanced),
        "fit_time": np.mean(fit_times),
        "y_true": np.concatenate(y_true),
        "y_pred": np.concatenate(y_pred),
    }


# Measures: each takes a fitted model and returns one number
def accuracy(model, x, y):
    return np.mean(model.predict(x) == y)


def misclassification_error(model, x, y):
    return np.mean(model.predict(x) != y)


def rmse(model, x, y):
    """Root mean squared error between predicted probabilities and the true composer (one-hot)."""
    one_hot = np.eye(len(model.classes_))[y]
    return np.sqrt(np.mean((model.predict_proba(x) - one_hot) ** 2))


def cross_entropy(model, x, y):
    return sklearn.metrics.log_loss(y, model.predict_proba(x), labels=model.classes_)


def plot_curves(position, name, param, values, results, measure, log_x=False):
    """Plot training vs testing score in subplot `position` of a 2x2 grid (lower is better).

    Points are the mean over N_TRIALS trials; error bars are one standard deviation across trials.
    """
    training = [r["train"] for r in results]
    testing = [r["test"] for r in results]
    best_index = np.argmin(testing)

    print(f"\n{name} ({measure}, mean ± SD over {N_TRIALS} trials):")
    for v, r in zip(values, results):
        print(f"  {param} = {v}: training {r['train']:.3f} ± {r['train_std']:.3f}, "
              f"testing {r['test']:.3f} ± {r['test_std']:.3f}")

    plt.subplot(2, 2, position)
    plt.errorbar(values, training, yerr=[r["train_std"] for r in results], capsize=3,
                 label=f"Training {measure}")
    plt.errorbar(values, testing, yerr=[r["test_std"] for r in results], capsize=3,
                 label=f"Testing {measure}")
    if log_x:
        plt.xscale("log")
    plt.title(f"{name}\nBest {param} = {values[best_index]}, Best {measure}: "
              f"{testing[best_index]:.3f} ± {results[best_index]['test_std']:.3f}")
    plt.xlabel(param)
    plt.ylabel(measure)
    plt.legend()
    plt.grid()


def best_setting(name, param, values, results):
    """The setting with the highest testing balanced accuracy, for the comparison plot."""
    best = max(range(len(values)), key=lambda i: results[i]["balanced_accuracy"])
    return {"model": name, "setting": f"{param} = {values[best]}", **results[best]}


def print_analysis(row, composers):
    """Balanced accuracy, per-composer precision/recall, confusion matrix and most common mistakes."""
    n = len(composers)
    labels = list(range(n))
    print(f"\n{'=' * 80}\n{row['model']}, {row['setting']}")
    print(f"Balanced accuracy (mean ± SD over {N_TRIALS} trials): "
          f"training {row['train_balanced_accuracy']:.3f} ± {row['train_balanced_accuracy_std']:.3f}, "
          f"testing {row['balanced_accuracy']:.3f} ± {row['balanced_accuracy_std']:.3f}")

    confusion = sklearn.metrics.confusion_matrix(row["y_true"], row["y_pred"], labels=labels).T
    print(f"Confusion matrix, rows = predicted, columns = actual, summed over {N_TRIALS} trials:")
    print(composers.tolist())
    with np.printoptions(linewidth=250):
        print(confusion)

    # Most common mistakes: (actual -> predicted), as a share of that composer's test pieces
    actual_totals = confusion.sum(axis=0)
    mistakes = [(confusion[p, a], a, p) for a in range(n) for p in range(n) if a != p and confusion[p, a] > 0]
    mistakes.sort(reverse=True)
    print("\nTop 10 confusions (actual -> predicted):")
    for count, a, p in mistakes[:10]:
        print(f"  {composers[a]} -> {composers[p]}: {count} "
              f"({count / actual_totals[a]:.0%} of {composers[a]})")


def plot_comparison(rows, n_composers):
    """Compare every model at its best setting: balanced accuracy and training time."""
    names = [f"{r['model']}\n{r['setting'].replace(', ', chr(10))}" for r in rows]  # one setting per line
    positions = np.arange(len(rows))
    width = 0.4

    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    # Error bars: one standard deviation across the N_TRIALS trials
    plt.bar(positions - width / 2, [r["train_balanced_accuracy"] for r in rows], width,
            yerr=[r["train_balanced_accuracy_std"] for r in rows], capsize=4,
            label="Training balanced accuracy")
    plt.bar(positions + width / 2, [r["balanced_accuracy"] for r in rows], width,
            yerr=[r["balanced_accuracy_std"] for r in rows], capsize=4,
            label="Testing balanced accuracy")
    plt.axhline(1 / n_composers, color="black", linestyle="--", label="Chance (random guessing)")
    best = max(rows, key=lambda r: r["balanced_accuracy"])
    plt.title(f"Balanced accuracy by model (mean ± SD over {N_TRIALS} trials)\n"
              f"Best: {best['model']}, {best['balanced_accuracy']:.3f} ± {best['balanced_accuracy_std']:.3f}")
    plt.xticks(positions, names)
    plt.ylabel("Balanced accuracy")
    plt.ylim(0, 1.2)  # headroom so the legend sits above the bars
    plt.yticks(np.arange(0, 1.01, 0.2))
    plt.legend(loc="upper center", ncol=3, fontsize=8.5)
    plt.grid(axis="y")

    plt.subplot(1, 2, 2)
    plt.bar(positions, [r["fit_time"] for r in rows])
    plt.yscale("log")
    plt.title("Training time per fit by model")
    plt.xticks(positions, names)
    plt.ylabel("Seconds (log scale)")
    plt.grid(axis="y")
    plt.tight_layout()


def logistic_regression(alpha):
    """scikit-learn 1.10 replaced C with alpha (C = 1 / alpha); older versions only have C."""
    try:
        return sklearn.linear_model.LogisticRegression(alpha=alpha, max_iter=1000)
    except TypeError:
        return sklearn.linear_model.LogisticRegression(C=1 / alpha, max_iter=1000)


def regression(x, y):
    """Logistic regression (regression for classes). Larger alpha = stronger regularization = smoother."""
    values = [0.01, 0.1, 1, 10, 100, 1000]
    results = [evaluate(logistic_regression(a), x, y, rmse) for a in values]
    plot_curves(1, "Logistic regression", "alpha", values, results, "RMSE", log_x=True)
    return best_setting("Logistic regression", "alpha", values, results)


def decision_tree(x, y):
    """Random forest: the average of 300 balanced decision trees, varying the minimum leaf size."""
    leaf_values = [1, 2, 5, 10, 20]
    results = [evaluate(sklearn.ensemble.RandomForestClassifier(n_estimators=300, min_samples_leaf=d, class_weight='balanced'),
                x, y, misclassification_error)
                for d in leaf_values]
    plot_curves(2, "Random forest", "leaf_size", leaf_values, results, "misclassification error")
    return best_setting("Random forest", "leaf_size", leaf_values, results)


def make_mlp(hidden_units=64, alpha=1.0):
    """hidden_units = 0 means no hidden layer. alpha = L2 regularization strength."""
    return sklearn.neural_network.MLPClassifier(hidden_layer_sizes=(hidden_units,) if hidden_units else (),
                                                activation='relu', # rectified linear
                                                learning_rate_init=0.001, # learning rate
                                                max_iter=1000, # number of iterations
                                                early_stopping=False, # no early stopping (with oversampling, copies would leak into its validation data)
                                                alpha=alpha) # L2 regularization


def neural_network(x, y, composers):
    """64 hidden units, varying alpha (L2 regularization)."""
    values = [0.0001, 0.001, 0.01, 0.1, 1, 10]  # alpha
    results = [evaluate(make_mlp(alpha=a), x, y, rmse) for a in values]
    plot_curves(3, "Neural network", "alpha", values, results, "RMSE", log_x=True)
    return best_setting("Neural network", "alpha", values, results)


def gradient_boosting(x, y, max_depth=2, learning_rate=0.05, subsample=0.7, max_features=2, min_samples_leaf=40):
    values = [5, 10, 15, 25, 50, 100, 150, 200] # number of trees
    results = [evaluate(sklearn.ensemble.GradientBoostingClassifier(
                    n_estimators=n, max_depth=max_depth, learning_rate=learning_rate,
                    subsample=subsample, max_features=max_features,
                    min_samples_leaf=min_samples_leaf),
                    x, y, cross_entropy)
                for n in values]
    plot_curves(4, "Gradient boosting", "n_estimators", values, results, "cross-entropy")
    return best_setting("Gradient boosting", "n_estimators", values, results)


if __name__ == "__main__":
    path = Path(kagglehub.dataset_download("soumikrakshit/classical-music-midi"))
    print("Path to dataset files:", path)
    x, y, composers = load_dataset(path)

    plt.figure(figsize=(13, 9))
    best = [
        regression(x, y),
        decision_tree(x, y),
        neural_network(x, y, composers),
        gradient_boosting(x, y, max_depth=2, learning_rate=0.05,
                          subsample=0.7, max_features=2, min_samples_leaf=40),
    ]
    plt.tight_layout()
    for row in best:
        print_analysis(row, composers)
    plot_comparison(best, len(composers))
    plt.show()