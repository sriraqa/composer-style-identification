from pathlib import Path
import warnings

import kagglehub
import numpy as np
import pretty_midi
import sklearn.metrics
import sklearn.model_selection
import sklearn.neural_network
import sklearn.preprocessing

path = Path(kagglehub.dataset_download("soumikrakshit/classical-music-midi"))

print("Path to dataset files:", path)

#Regression, decision trees, neural networks, gradient boosting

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


x, y = [], []
skipped = 0

# Each folder name is a composer
mid_files = sorted(p for p in path.rglob("*") if p.suffix.lower() in (".mid", ".midi"))
for mid_file in mid_files:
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

# Remove duplicates: pieces with identical features are the same music saved twice
_, first = np.unique(x.round(6), axis=0, return_index=True)
first = np.sort(first)
print(f"Removed {len(x) - len(first)} duplicate files")
x, y = x[first], y[first]

composers, counts = np.unique(y, return_counts=True)
print(f"Loaded {len(x)} files ({skipped} skipped), {x.shape[1]} features:")
print("  " + ", ".join(COMPOSITION_FEATURES.values()))
for composer, count in zip(composers, counts):
    print(f"  {composer}: {count}")

MIN_FILES_PER_COMPOSER = 5
too_few = composers[counts < MIN_FILES_PER_COMPOSER]
if len(too_few):
    print(f"Dropping composers with fewer than {MIN_FILES_PER_COMPOSER} files: {too_few.tolist()}")
    keep = ~np.isin(y, too_few)
    x, y = x[keep], y[keep]

# Integer labels (MLPClassifier's early stopping fails on string labels in sklearn 1.6)
composers, y = np.unique(y, return_inverse=True)

mlp = sklearn.neural_network.MLPClassifier(hidden_layer_sizes=(),
                                            activation='relu', # rectified linear
                                            learning_rate_init=1e-2, # learning rate
                                            max_iter=1000, # number of iterations
                                            early_stopping=False, # off: oversampled copies would leak into its validation set
                                            random_state=0) # random number seed for initialization

cv = sklearn.model_selection.StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
rng = np.random.default_rng(0)
accuracies, balanced_accuracies = [], []
confusion = np.zeros((len(composers), len(composers)), dtype=int)

for fold, (train_idx, test_idx) in enumerate(cv.split(x, y), start=1):
    x_train, y_train = x[train_idx], y[train_idx]
    x_test, y_test = x[test_idx], y[test_idx]

    # Oversample the training fold only: repeat random pieces from each composer until it has as many as the largest composer
    n_max = np.bincount(y_train).max()
    idx = np.concatenate([
        np.concatenate([members, rng.choice(members, n_max - len(members))])
        for members in (np.where(y_train == c)[0] for c in np.unique(y_train))
    ])
    x_train, y_train = x_train[idx], y_train[idx]

    scaler = sklearn.preprocessing.StandardScaler().fit(x_train)
    mlp.fit(scaler.transform(x_train), y_train)
    output = mlp.predict(scaler.transform(x_test))

    accuracies.append(np.mean(output == y_test))
    balanced_accuracies.append(sklearn.metrics.balanced_accuracy_score(y_test, output))
    # sklearn puts actual on rows; transpose so rows = predicted
    confusion += sklearn.metrics.confusion_matrix(y_test, output, labels=range(len(composers))).T
    print(f"Fold {fold}: accuracy {accuracies[-1]:.3f}, balanced accuracy {balanced_accuracies[-1]:.3f}")

print(f"Accuracy: {np.mean(accuracies):.3f} ± {np.std(accuracies):.3f}")
print(f"Balanced accuracy: {np.mean(balanced_accuracies):.3f} ± {np.std(balanced_accuracies):.3f}")
print("Rows = predicted, columns = actual (all folds):", composers.tolist())
print(confusion)
