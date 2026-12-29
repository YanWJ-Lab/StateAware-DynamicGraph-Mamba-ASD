"""Versioned, conditional log-domain evaluation of the ordinary GHMM transition M-step.

All nonzero ordinary-count rows use installed hmmlearn arithmetic unchanged.
No prior, initialization, observation, or emission-model parameters are changed.
Private sufficient-statistics API audited against hmmlearn 0.3.3.
"""
import numpy as np
import hmmlearn
from scipy.special import logsumexp
from hmmlearn import _hmmc
from hmmlearn.hmm import GaussianHMM

LOGSAFE_VERSION = 'ghmm-logcount-underflow-v1'
SUPPORTED_HMMLEARN = '0.3.3'


class LogSafeGaussianHMM(GaussianHMM):
    """Same constructor/parameters as GaussianHMM; an exact-zero-row numerical fallback."""

    def _init(self, X, lengths=None):
        if hmmlearn.__version__ != SUPPORTED_HMMLEARN:
            raise RuntimeError('GHMM log-count API requires reviewed hmmlearn '+SUPPORTED_HMMLEARN)
        result = super()._init(X, lengths)
        self.logsafe_version_ = LOGSAFE_VERSION
        self.logsafe_events_ = []
        self.logsafe_iteration_ = 0
        return result

    def _do_estep(self, X, lengths):
        # Keep the ORIGINAL ordinary sufficient statistics, resetting only the diagnostic log accumulator.
        self._logsafe_log_counts = np.full((self.n_components, self.n_components), -np.inf)
        return super()._do_estep(X, lengths)

    def _accumulate_sufficient_statistics_log(self, stats, X, lattice,
                                             posteriors, fwdlattice, bwdlattice):
        result = super()._accumulate_sufficient_statistics_log(
            stats, X, lattice, posteriors, fwdlattice, bwdlattice)
        if 't' in self.params and len(X) > 1:
            # Same installed log-xi computation; do not exponentiate away its finite tiny support.
            # logaddexp also preserves correct aggregation for multiple independent sequences.
            log_counts = _hmmc.compute_log_xi_sum(
                fwdlattice, self.transmat_, bwdlattice, lattice)
            self._logsafe_log_counts = np.logaddexp(self._logsafe_log_counts, log_counts)
        return result

    def _do_mstep(self, stats):
        allowed = self.transmat_ > 0 if 't' in self.params else None
        result = super()._do_mstep(stats)
        self.logsafe_iteration_ = getattr(self, 'logsafe_iteration_', 0) + 1
        if 't' not in self.params:
            return result
        zero_rows = np.flatnonzero(self.transmat_.sum(axis=1) == 0)
        if not len(zero_rows):
            return result  # Ordinary path remains bit-for-bit installed hmmlearn output.
        if self.implementation != 'log' or not np.all(np.asarray(self.transmat_prior) == 1.):
            raise ValueError('Zero transition row outside reviewed log/ML parameterization')
        if not hasattr(self, 'logsafe_events_'):
            self.logsafe_events_ = []
        for state in zero_rows:
            counts = stats['trans'][state]
            if not np.isfinite(counts).all() or not np.all(counts == 0):
                raise ValueError('Zero transition row is not whole-row ordinary-count underflow')
            log_counts = self._logsafe_log_counts[state].copy()
            log_counts[~allowed[state]] = -np.inf  # Never resurrect forbidden transitions.
            normalizer = logsumexp(log_counts)
            if not np.isfinite(normalizer):
                raise ValueError('No finite log transition support; refusing arbitrary zero-row filling')
            row = np.exp(log_counts - normalizer)
            if not np.isfinite(row).all() or not np.isclose(row.sum(), 1.):
                raise ValueError('Nonfinite or unnormalized log-domain transition estimate')
            # The original ML ratio N_ij/sum_j N_ij, evaluated without first underflowing N_ij.
            self.transmat_[state] = row
            self.logsafe_events_.append(dict(
                version=LOGSAFE_VERSION, iteration=self.logsafe_iteration_, state_id=int(state),
                ordinary_expected_outgoing=float(counts.sum()),
                log_expected_outgoing=float(normalizer),
                log_counts=[float(v) if np.isfinite(v) else '-inf' for v in log_counts],
                normalized_row=row.tolist(), prior_changed=False))
        return result
