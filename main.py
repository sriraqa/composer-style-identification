from pathlib import Path
import warnings

import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pretty_midi
import sklearn.ensemble
import sklearn.linear_model
import sklearn.metrics
import sklearn.model_selection
import sklearn.neural_network
import sklearn.preprocessing
import sklearn.tree

# Switches: set to True to turn each step back on
REMOVE_DUPLICATES = True
CROSS_VALIDATION = True
OVERSAMPLING = True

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
    """Train and test the model, using cross-validation and oversampling if switched on.

    Returns (mean training score, mean testing score, true labels, predictions) for the test pieces.
    """
    if CROSS_VALIDATION:
        cv = sklearn.model_selection.StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        splits = cv.split(x, y)
    else:
        splits = [sklearn.model_selection.train_test_split(
            np.arange(len(y)), test_size=0.2, shuffle=True, stratify=y, random_state=0)]
    rng = np.random.default_rng(0)
    train_scores, test_scores, y_true, y_pred = [], [], [], []
    for train_idx, test_idx in splits:
        x_fit, y_fit = x[train_idx], y[train_idx]
        if OVERSAMPLING:
            x_fit, y_fit = oversample(x_fit, y_fit, rng)
        scaler = sklearn.preprocessing.StandardScaler().fit(x_fit)
        model.fit(scaler.transform(x_fit), y_fit)
        x_train, x_test = scaler.transform(x[train_idx]), scaler.transform(x[test_idx])
        train_scores.append(score(model, x_train, y[train_idx]))
        test_scores.append(score(model, x_test, y[test_idx]))
        y_true.append(y[test_idx])
        y_pred.append(model.predict(x_test))
    return np.mean(train_scores), np.mean(test_scores), np.concatenate(y_true), np.concatenate(y_pred)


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
    """Plot training vs testing score in subplot `position` of a 2x2 grid (lower is better)."""
    training = [r[0] for r in results]
    testing = [r[1] for r in results]
    best_index = np.argmin(testing)

    plt.subplot(2, 2, position)
    plot = plt.semilogx if log_x else plt.plot
    plot(values, training, label=f"Training {measure}")
    plot(values, testing, label=f"Testing {measure}")
    plt.title(f"{name}\nBest {param} = {values[best_index]}, Best {measure}: {testing[best_index]:.3f}")
    plt.xlabel(param)
    plt.ylabel(measure)
    plt.legend()
    plt.grid()


def print_results(name, param, values, results, measure):
    print(f"\n{name} ({measure}):")
    for value, (train, test, *_) in zip(values, results):
        print(f"  {param} = {value}: training {train:.3f}, testing {test:.3f}")


def regression(x, y):
    """Logistic regression (regression for classes). Smaller C = stronger regularization = smoother."""
    values = [0.001, 0.01, 0.1, 1, 10, 100]
    results = [evaluate(sklearn.linear_model.LogisticRegression(C=c, max_iter=5000), x, y, rmse)
                for c in values]
    print_results("Logistic regression", "C", values, results, "RMSE")
    plot_curves(1, "Logistic regression", "C", values, results, "RMSE", log_x=True)


def decision_tree(x, y):
    values = list(range(1, 16))
    results = [evaluate(sklearn.tree.DecisionTreeClassifier(max_depth=d, random_state=0),
                x, y, misclassification_error)
                for d in values]
    print_results("Decision tree", "max_depth", values, results, "misclassification error")
    plot_curves(2, "Decision tree", "max_depth", values, results, "misclassification error")


def make_mlp(hidden_units=32):
    """hidden_units = 0 means no hidden layer."""
    return sklearn.neural_network.MLPClassifier(hidden_layer_sizes=(hidden_units,) if hidden_units else (),
                                                activation='relu', # rectified linear
                                                learning_rate_init=1e-2, # learning rate
                                                max_iter=1000, # number of iterations
                                                early_stopping=not OVERSAMPLING, # stop training if validation data gets worse (off with oversampling: copies would leak into it)
                                                random_state=0) # random number seed for initialization


def neural_network(x, y, composers):
    values = [0, 8, 16, 32, 64, 128]  # hidden units
    results = [evaluate(make_mlp(h), x, y, rmse) for h in values]
    print_results("Neural network", "hidden units", values, results, "RMSE")
    plot_curves(3, "Neural network", "hidden units", values, results, "RMSE")

    train, test, y_true, y_pred = evaluate(make_mlp(), x, y, accuracy)
    print(f"\nNeural network, 32 hidden units (accuracy): training {train:.3f}, testing {test:.3f}")
    print(f"  Balanced accuracy: {sklearn.metrics.balanced_accuracy_score(y_true, y_pred):.3f}")
    # sklearn puts actual on rows; transpose so rows = predicted
    confusion = sklearn.metrics.confusion_matrix(y_true, y_pred, labels=range(len(composers))).T
    print("  Rows = predicted, columns = actual:", composers.tolist())
    print(confusion)


def gradient_boosting(x, y, max_depth=3, learning_rate=0.1):
    values = [10, 25, 50, 100, 200]  # number of trees
    results = [evaluate(sklearn.ensemble.GradientBoostingClassifier(
                    n_estimators=n, max_depth=max_depth, learning_rate=learning_rate, random_state=0),
                    x, y, cross_entropy)
                for n in values]
    print_results("Gradient boosting", "n_estimators", values, results,
                    f"cross-entropy, max_depth={max_depth}, learning_rate={learning_rate}")
    plot_curves(4, "Gradient boosting", "n_estimators", values, results, "cross-entropy")


if __name__ == "__main__":
    path = Path(kagglehub.dataset_download("soumikrakshit/classical-music-midi"))
    print("Path to dataset files:", path)
    x, y, composers = load_dataset(path)

    plt.figure(figsize=(13, 9))
    regression(x, y)
    decision_tree(x, y)
    neural_network(x, y, composers)
    gradient_boosting(x, y)
    plt.tight_layout()
    plt.show()
