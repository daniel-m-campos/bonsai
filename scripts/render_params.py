"""Render docs/api/parameters.md from the committed config extraction.

The source of truth is the config section descriptors and the
default-constructed structs under `include/bonsai/config/`. The `bonsai
params` command dumps that default `Config` as TOML straight from the real
structs (`src/cli/params.cpp` calls `config::dump_toml`). This generator
never parses C++: it reads the committed JSON extraction of that dump and
merges a hand-maintained effect line per knob, so every parameter carries a
type, a default, and an effect on the model.

    bonsai params | python3 scripts/render_params.py --extract          # refresh JSON
    bonsai params | python3 scripts/render_params.py --extract --check  # CI: JSON vs structs
    python3 scripts/render_params.py                                    # rewrite page
    python3 scripts/render_params.py --check                            # CI: page vs JSON

Run the extract step through `make params-json`; it needs the built CLI and
Python 3.11+ (`tomllib`, imported lazily so the page check stays 3.9-clean).
The page check reads only the committed JSON, stdlib-only on every supported
Python, so the python job never builds C++ to verify the page. A knob with no
effect line is a hard error listing the names, so a new knob forces
documentation.

Freshness has two gates. The page check holds page-against-JSON in the
python job; `make params-check` holds JSON-against-structs in the build-test
job, which already has the CLI, so a knob added in C++ without
`make params-json` fails CI naming the knob instead of silently missing from
the reference.
"""

from __future__ import annotations

import json
import pathlib
import struct
import sys

from _render_common import md_table, write_or_check

REPO = pathlib.Path(__file__).resolve().parents[1]
SRC = REPO / "docs" / "api" / "parameters.src.json"
OUT = REPO / "docs" / "api" / "parameters.md"

# Section reading order (most-tuned first); any section absent here is
# appended in sorted order so a new section still renders.
SECTION_ORDER = [
    "dispatch",
    "booster",
    "tree",
    "sampler",
    "bin_mapper",
    "objective",
    "metrics",
    "data",
    "parallel",
]

SECTION_INTRO = {
    "dispatch": "Selects the algorithm: which loss, which tree grower, which row sampler.",
    "booster": "The boosting loop: how many trees, how strongly each contributes, when to stop.",
    "tree": "Per-tree shape and regularization, the primary overfitting controls.",
    "sampler": "Row subsampling, active only for the `bernoulli`, `goss` and `mvs` samplers.",
    "bin_mapper": "Histogram binning: how feature values become the bins that splits search over.",
    "objective": "Extra parameters read only by the matching objective.",
    "metrics": "Which metrics to report during fit and eval; no effect on the trained model.",
    "data": "Dataset IO for the CLI; the Python API passes arrays instead of paths. Missing values are NaN everywhere: in a CSV write the literal `nan`, since an empty field is a parse error naming its row and column.",
    "parallel": "Compute placement: CPU threads and CUDA device. A fixed `n_threads` gives the same model bits on every run; another thread count can move them within numerical tolerance (u16 bins, `max_bin` above 256, stay bit-identical at any count), and so can `n_threads = 0` on hosts with different core counts.",
}

# One effect-on-model line per dotted knob (type and default come from the
# extraction). Keep each under 25 words, concrete about the model effect.
EFFECTS = {
    # dispatch
    "dispatch.objective_name": "Training loss: mse, mae, huber, quantile, poisson, logloss, or softmax. Sets the gradients, the link, and the default metrics.",
    "dispatch.grower_name": "Tree-growth strategy: depthwise, leafwise, or levelwise (plus cuda_ variants). Leafwise cuts loss faster per node; levelwise builds symmetric trees.",
    "dispatch.sampler_name": "Row-sampling strategy: all_rows, bernoulli (uniform subsample), goss (keeps large-gradient rows), or mvs (keeps a row with probability proportional to its gradient score and weights it by the inverse). Trades a little accuracy for training speed.",
    # booster
    "booster.n_iters": "Number of boosting rounds. More rounds lower training loss but risk overfitting; pair with a smaller learning_rate.",
    "booster.learning_rate": "Shrinks each tree's contribution. Lower values need more rounds but generalize better, the classic accuracy-versus-iterations trade.",
    "booster.random_seed": "Seeds every draw the fit makes: row sampling, DART drops and, together with tree.feature_seed, the feature_fraction draws. Fixing it makes a run reproducible bit for bit.",
    "booster.log_intervals": "Progress-logging frequency during `bonsai fit`. 0 is silent; higher prints more metric ticks. CLI-only: the Python API prints nothing and records the objective's loss on the eval set in `eval_history` instead. No effect on the trained model.",
    "booster.early_stopping_rounds": "Stop when the first validation objective stalls this many rounds. The fit keeps the rounds up to its best validation loss, whether it stopped or ran out its n_iters. 0 disables it; needs a valid set.",
    "booster.dart_drop_rate": "DART: probability of dropping each existing tree per round. Above 0 enables DART regularization; incompatible with early stopping.",
    "booster.model_shrink_rate": "Model shrinkage: every round after the first multiplies the model built so far by a factor under 1 before it takes gradients. 0 disables it.",
    "booster.model_shrink_mode": "The round's factor: `constant` is 1 - rate x learning_rate, `decreasing` is 1 - rate / round. Read only when the rate is above 0.",
    "booster.model_shrink_init": "Whether shrinkage also scales the initial score, as CatBoost does. Off shrinks the trees toward it, which is safe on a target far from zero.",
    # tree
    "tree.min_child_hess": "Minimum hessian each child of a split must hold, or the candidate is rejected. Under squared error a row weighs 1, so this counts rows.",
    "tree.min_gain_to_split": "Minimum loss reduction to accept a split. Raising it prunes low-value splits and shrinks trees, curbing overfitting.",
    "tree.lambda_l2": "L2 penalty on leaf weights. Higher values shrink leaf outputs toward zero, smoothing predictions and reducing variance.",
    "tree.lambda_l1": "L1 penalty on leaf weights. Above 0 pushes small leaf outputs to exactly zero, a sparser, more regularized fit.",
    "tree.max_depth": "Maximum tree depth. Deeper trees capture more feature interactions but overfit and cost more; the primary complexity knob.",
    "tree.min_data_in_leaf": "Rows a node needs to split at all, twice this value. It gates the node, not the child: min_child_hess is the per-child floor.",
    "tree.max_leaves": "Leaf cap for leafwise growth. 0 is unbounded (depth-capped). A budget of 0 or of 2^max_depth and above cannot bind, so that tree is grown by the depthwise plane. Fewer leaves regularize; more leaves fit finer structure.",
    "tree.feature_fraction": "Fraction of features sampled per tree. Below 1 decorrelates trees and speeds training, often improving generalization.",
    "tree.feature_seed": "Seeds the per-tree feature_fraction draws together with booster.random_seed, so two fits that share random_seed and differ here draw different features. Fixing both keeps feature subsampling reproducible across runs.",
    "tree.monotone_constraints": "Per-feature monotone direction: +1 increasing, -1 decreasing, 0 free. Forces predictions to respect known monotonic relationships. Honored by every grower.",
    "tree.interaction_constraints": "Feature groups allowed to interact on one tree path. Restricts which features co-split, encoding domain structure and limiting interactions.",
    # sampler
    "sampler.subsample": "bernoulli and mvs samplers: fraction of rows drawn per tree, in expectation under mvs. Below 1 adds randomness and speed, trading accuracy for less overfitting.",
    "sampler.top_rate": "goss sampler: fraction of large-gradient rows always kept. Higher retains more of the informative rows goss prioritizes.",
    "sampler.other_rate": "goss sampler: fraction sampled from the remaining small-gradient rows. Higher samples more, nearer full-data accuracy but slower.",
    "sampler.generator": "bernoulli sampler: `philox` decides each row from a counter of the seed, the round and the row, on every thread or on the device; `mt19937` draws as releases up to 2.13 did, which a model fit there needs to refit to the same bytes.",
    "sampler.mvs_reg": "mvs sampler: weight of the squared hessian in a row's score, CatBoost's `mvs_reg`. 0 samples by gradient size alone and a large value approaches the uniform draw; -1, the default, derives it each round from the gradients.",
    # bin_mapper
    "bin_mapper.max_bin": "Histogram bins per feature. More bins give finer split candidates at higher histogram cost; measured standings use 255 and were insensitive to small changes near it.",
    "bin_mapper.n_samples": "Rows sampled to compute bin edges. More gives more accurate quantiles at higher binning cost; the default already stabilizes edges.",
    "bin_mapper.seed": "Seeds the row sample used for bin-edge quantiles. Fixing it keeps bin boundaries reproducible across runs.",
    "bin_mapper.min_data_in_bin": "Minimum rows per histogram bin. Higher values merge sparse bins, coarsening splits and guarding against noise-driven cuts.",
    # objective
    "objective.huber_delta": "huber objective: residual half-width of the L2 zone. Smaller behaves more like L1 (robust to outliers), larger like L2.",
    "objective.quantile_alpha": "quantile objective: the target quantile in (0, 1). 0.5 is the median; higher tilts predictions toward that upper quantile.",
    "objective.n_targets": "regression objectives: targets per row, the width of a 2-D y. The Python API sets it from the label block; a fit grows one tree per target per round and predicts one column per target.",
    "objective.n_classes": "softmax objective: number of classes, labels 0 to K-1. Must match the data; sets the trees-per-round multiplier.",
    # metrics
    "metrics.fit": "Metric names reported during fit. Empty uses the objective's defaults. Each name must be a built-in metric for the objective's task, or the fit is refused. Reporting only, no effect on the model.",
    "metrics.eval": "Metric names reported during eval. Empty uses the objective's defaults. Each name must be a built-in metric for the objective's task, or the fit is refused. Reporting only, no effect on the model.",
    # data
    "data.train": "Path to the training dataset. The CLI reads it; the Python API passes arrays instead.",
    "data.test": "Path to a test dataset scored after fit. CLI-only, like train.",
    "data.valid": "Paths to validation datasets. The first drives early stopping; all are scored each logging tick.",
    "data.format": "Input file format: csv or libsvm. Selects the parser and must match the files.",
    "data.header": "Whether CSV inputs have a header row. The wrong setting misreads the first row as data or as names.",
    "data.label_column": "Zero-based index of the label column in CSV inputs. Points the parser at the target.",
    "data.weight_column": "Zero-based index of a per-row weight column. -1 means unweighted; a valid index weights the loss per row.",
    "data.ignore_columns": "Zero-based column indices to drop before training. Excludes ids or leaks without editing the file.",
    "data.libsvm_n_features": "libsvm only: force the feature count. 0 infers from the max index; set it when a split's max index is lower.",
    # parallel
    "parallel.n_threads": "CPU threads for training. 0 auto-detects hardware threads, capped at 16 and at the CPU quota of a quota-limited container. An explicit count over that quota is honored, so the model stays reproducible, and warns once. Set OMP_WAIT_POLICY=passive where the pool is oversubscribed. Worker threads bind to one core each, one package first, unless OMP_PROC_BIND or OMP_PLACES is set; OMP_PROC_BIND=false leaves placement to the scheduler, for several fits sharing one container.",
    "parallel.device_id": "CUDA device for cuda_ growers. Placement only: ignored by CPU growers and deliberately not stored in the model.",
}


def extract() -> int:
    """Write the JSON extraction of `bonsai params` on stdin, or `--check` it.

    The check compares the fresh dump against the committed file and names
    every knob that appeared, vanished, or changed its default, so the
    author learns which declaration moved rather than that something did.
    """
    out = extraction(sys.stdin.read())
    n = sum(len(v) for v in out.values())
    if "--check" not in sys.argv:
        SRC.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        print(f"wrote {SRC.relative_to(REPO)} ({n} keys from bonsai params)")
        return 0
    drift = extraction_drift(json.loads(SRC.read_text()), out)
    if drift:
        print(
            f"ERROR: {SRC.relative_to(REPO)} is behind the config structs "
            f"({', '.join(drift)}); run make params-json",
            file=sys.stderr,
        )
        return 1
    print(f"parameters extraction: in sync ({n} keys match bonsai params)")
    return 0


def extraction(toml_text: str) -> dict[str, dict]:
    """The committed JSON's content for one `bonsai params` dump."""
    if sys.version_info < (3, 11):
        raise SystemExit("the extract paths (make params-json, params-check) need Python 3.11+")
    import tomllib

    data = tomllib.loads(toml_text)
    out: dict[str, dict] = {}
    for section in sorted(data):
        cleaned: dict[str, object] = {}
        for key in sorted(data[section]):
            value = data[section][key]
            cleaned[key] = _clean_float(value) if isinstance(value, float) else value
        out[section] = cleaned
    return out


def extraction_drift(committed: dict[str, dict], fresh: dict[str, dict]) -> list[str]:
    """Dotted knobs on which the committed extraction and a fresh one differ."""
    flat_old = {f"{s}.{k}": v for s, keys in committed.items() for k, v in keys.items()}
    flat_new = {f"{s}.{k}": v for s, keys in fresh.items() for k, v in keys.items()}
    added = [f"added {d}" for d in sorted(flat_new.keys() - flat_old.keys())]
    removed = [f"removed {d}" for d in sorted(flat_old.keys() - flat_new.keys())]
    changed = [
        f"{d} default {flat_old[d]!r} -> {flat_new[d]!r}"
        for d in sorted(flat_old.keys() & flat_new.keys())
        if flat_old[d] != flat_new[d]
    ]
    return added + removed + changed


def type_label(value) -> str:
    """The human type column for one knob."""
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "list"
    return "?"


def fmt_default(value) -> str:
    """The default-value column for one knob."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return '""' if value == "" else f'"{value}"'
    if isinstance(value, list):
        return "[]" if not value else json.dumps(value)
    if isinstance(value, float):
        r = repr(value)
        return r if ("." in r or "e" in r) else r + ".0"
    return str(value)


def sections_from_src() -> tuple[dict[str, list[tuple]], list[str]]:
    """Return {section: [(leaf, dotted, type, default), ...]} plus all dotted
    keys."""
    data = json.loads(SRC.read_text())
    sections: dict[str, list[tuple]] = {}
    for sec, keys in data.items():
        sections[sec] = [
            (leaf, f"{sec}.{leaf}", type_label(v), fmt_default(v)) for leaf, v in keys.items()
        ]
    for sec in sections:
        sections[sec].sort(key=lambda row: row[0])
    dotted = [row[1] for rows in sections.values() for row in rows]
    return sections, dotted


HEADER = """<!-- GENERATED by scripts/render_params.py from docs/api/parameters.src.json. Edit the generator or run `make params-json`, not this page. -->

# Parameters

This page lists every training knob, with its type, default, and effect on the model. Set any parameter three ways: on the CLI with `--set tree.max_depth=8`, under `[tree]` in a TOML config, or in Python with `params={"tree.max_depth": 8}`. Run `bonsai params` to print the whole default config as TOML.

The table below is generated from `docs/api/parameters.src.json`, extracted from the default `Config` by `make params-json` (which runs `bonsai params`). CI checks the page against that JSON and the JSON against the built CLI, so a knob added or renamed in the structs fails the build until `make params-json` is re-run.
"""


def render() -> str:
    """The full parameters-reference page body."""
    sections, _ = sections_from_src()
    ordered = [s for s in SECTION_ORDER if s in sections]
    ordered += sorted(s for s in sections if s not in SECTION_ORDER)
    parts = [HEADER]
    for sec in ordered:
        block = [f"## {sec}"]
        if sec in SECTION_INTRO:
            block.append("\n" + SECTION_INTRO[sec])
        rows = [
            [_anchored_name(leaf, dotted), typ, f"`{default}`", EFFECTS[dotted]]
            for leaf, dotted, typ, default in sections[sec]
        ]
        block.append("\n" + md_table(["parameter", "type", "default", "effect"], rows))
        parts.append("\n".join(block) + "\n")
    return "\n".join(parts)


def _anchored_name(leaf: str, dotted: str) -> str:
    """The name cell, linked to its own row so every knob has a URL equal to
    its dotted key: `#tree.max_depth`."""
    return f"[`{leaf}`](#{dotted}){{ #{dotted} .bz-param }}"


def coverage_error() -> str | None:
    """Non-empty when a config section is missing from SECTION_ORDER."""
    _, dotted = sections_from_src()
    known = set(dotted)
    missing = sorted(d for d in dotted if d not in EFFECTS)
    stale = sorted(e for e in EFFECTS if e not in known)
    problems = []
    if missing:
        problems.append(
            f"knobs with no effect line (add one to EFFECTS in scripts/render_params.py): {missing}"
        )
    if stale:
        problems.append(
            "effect lines for knobs not in the extraction (remove them or "
            f"re-run make params-json): {stale}"
        )
    return "; ".join(problems) if problems else None


def main() -> int:
    """Write (or --check) the parameters reference."""
    if "--extract" in sys.argv:
        return extract()
    err = coverage_error()
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    text = render()
    n = sum(len(rows) for rows in sections_from_src()[0].values())
    return write_or_check(
        {OUT: text},
        repo=REPO,
        script="scripts/render_params.py",
        label="parameters reference",
        detail=f"{n} knobs",
    )


def _clean_float(x: float) -> float:
    """Shortest decimal that round-trips to the same float32 the struct holds.

    `dump_toml` widens float32 fields to double, so a 0.05F default prints as
    0.05000000074505806. Recover the intended short value by finding the
    fewest significant digits that pack back to the identical float32.
    """
    target = struct.pack("<f", x)
    for prec in range(1, 10):
        s = f"{x:.{prec}g}"
        if struct.pack("<f", float(s)) == target:
            return float(s)
    return x


if __name__ == "__main__":
    sys.exit(main())
