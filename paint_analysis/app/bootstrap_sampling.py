"""Reproducible whole-origami sampling without copying localization arrays."""
import hashlib

import numpy as np


def bootstrap_weights(template, candidate_ids, count, seed):
    """Return draw multiplicities in candidate order; count=0 uses every origami.

    Independent template streams and sorted candidate IDs keep draws unchanged
    by table sorting, other templates, and compact-session row ordering.
    A multinomial draw is equivalent to count independent uniform draws with
    replacement, but takes memory proportional to observed origami, not count.
    """
    ids = np.asarray(candidate_ids)
    if not count or not len(ids):
        return np.ones(len(ids), dtype=np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f'{template}: bootstrap requires unique candidate identifiers.')
    digest = hashlib.sha256(str(template).encode('utf-8')).digest()[:16]
    entropy = [int(seed), *np.frombuffer(digest, dtype='<u4').tolist()]
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    weights = np.empty(len(ids), dtype=np.int64)
    weights[np.argsort(ids)] = rng.multinomial(int(count), np.full(len(ids), 1 / len(ids)))
    return weights


def accepted_sampling(template, picks, settings):
    indices = np.flatnonzero(picks.accepted_mask)
    ids = np.asarray(getattr(picks, 'candidate_indices', np.arange(len(picks.accepted_mask))))[indices]
    weights = bootstrap_weights(template, ids, settings.bootstrap_count, settings.bootstrap_seed)
    return indices, ids, weights


def sampling_report(candidate_ids, weights, enabled):
    return dict(reconstruction_draws=int(weights.sum()), unique_sampled_origami=int(np.count_nonzero(weights)),
                **(dict(bootstrap_candidate_indices=np.asarray(candidate_ids).tolist(),
                        bootstrap_multiplicities=np.asarray(weights).tolist()) if enabled else {}))


def bootstrap_description(settings):
    return dict(enabled=bool(settings.bootstrap_count), count_per_template=int(settings.bootstrap_count),
                seed=int(settings.bootstrap_seed), algorithm='sha256-template-seed-pcg64-multinomial-v1',
                meaning='Uniform sampling with replacement of whole accepted origami within each template. '
                'Multiplicity weights reuse the same observations; draws are not new independent measurements. '
                'Zero-accepted templates remain missing. Physical shared-localization exclusion is computed '
                'before resampling and is unchanged by duplicate draws.')
