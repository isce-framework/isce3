from collections import defaultdict
from isce3.core import Orbit, Attitude, Linspace
from isce3.geometry import DEMInterpolator
import logging
from pathlib import Path
from nisar.products.readers.antenna import AntennaParser
from nisar.products.readers.instrument import InstrumentParser
from nisar.products.readers.Raw import (
    Raw, chirpcorrelator_caltype_from_raw, range_delay_sequential_tx_from_raw
)
from nisar.antenna import (
    TxTrmInfo, RxTrmInfo, TxBMF, RxDBF, CalPath
)
from nisar.antenna.beamformer import get_pulse_index
from nisar.antenna.rx_channel_imbalance_helpers import (
    compute_all_rx_channel_imbalances_from_l0b,
    _is_product_from_second_band,
    compute_true_peak_correlator
)
import numpy as np

log = logging.getLogger("nisar.antenna.pattern")

# A constant used for normalizing magnitude of total TX power estimated
# from HCAL and used as amplitude scalar in TX weight normalization.
# The value is obtained from H-pol HCAL HRT of RCID=240 collected
# on 02/09/2026 to avoid noticeable change in already-computed AbsCal.
HCAL_NORM = 9505.985


def find_changes(x):
    """
    Find indices where the value of x changes.

    Parameters
    ----------
    x : np.ndarray
        One- or two-dimensional array of values.

    Returns
    -------
    changes : numpy.ndarray
        Sorted indices i where x[i] is different from x[i-1].
    """
    if x.ndim == 1:
        i = np.diff(x).nonzero()[0]
        return i + 1
    if x.ndim > 2:
        raise NotImplementedError("unsupported ndim for find_changes")
    # The difference between each adjacent pair of rows.
    rowdiff = np.diff(x, axis=0)
    # True for each pair of rows if any corresponding element was different
    # between them.
    anydiff = np.any(rowdiff, axis=1)
    # Get indices of True values in the above.
    i = anydiff.nonzero()[0]
    return i + 1


class TimingFinder:
    """Helper class for finding when timing telemetry changes.

    Parameters
    ----------
    pulse_times : sequence of float
        Time tag of each pulse in seconds since an epoch.
    rd : sequence of sequence of int
        Round trip time at starting elevation angle in Time-To-Angle LUT
        calculated with respect to transmit pulse.  This value along with `wd`
        determines data window position (DWP) for each channel.  Time units are
        'fs_win' clock sample counts (typically 240 MHz for NISAR).  The object
        should have shape (m, n) where m == len(pulse_times) and n is the
        number of RX channels.
    wd : sequence of sequence of int
        Receive window delay to first valid data sample relative to RD.
        Value is provided as 'fs_win' clock sample counts.
        Same units and shape as `rd`.
    wl : sequence of sequence of int
        Length of receive data window provided as 'fs_win' clock sample counts.
        Same units and shape as `rd`.

    Attributes
    ------------
    changes : array of int
        Pulse indices where changes of input parameters occur
    time_changes : array of float
        Pulse times where changes of input parameter occur
    """

    def __init__(self, pulse_times, rd, wd, wl):
        self.pulse_times = pulse_times
        self.rd = rd
        self.wd = wd
        self.wl = wl
        rows = np.hstack((rd, wd, wl))
        # append 0 to simplify logic
        self.changes = np.hstack(([0], find_changes(rows)))
        self.time_changes = pulse_times[self.changes]

    def get_dbf_timing(self, t):
        """
        Get range timing parameters corresponding to a given azimuth time.

        Parameters
        ----------
        t : float
            Time in seconds (since same epoch as pulse_times)

        Returns
        -------
        tuple[Sequence[int], Sequence[int], Sequence[int]]
            RD, WD, WL at time `t`.
            Each has shape (n,) where n is the number of RX channels.
            See constructor for the meaning of these timing values.
        """
        # Searching through just the change times is faster than searching
        # the whole `pulse_times` array (which may be nonuniform).  However
        # we have to give up `nearest` semantics.  NISAR timing can't update
        # faster than once every 10 seconds, and we assume it's okay if we
        # possibly mess up that often.
        k = get_pulse_index(self.time_changes, t, nearest=False)
        i = self.changes[k]
        return self.rd[i], self.wd[i], self.wl[i]


def build_tx_trm(raw: Raw, pulse_times: np.ndarray, freq_band: str,
                 tx_pol: str):
    """Build TxTrmInfo object """
    # Parse Tx-related Cal stuff used for Tx BMF
    tx_chanl = raw.getListOfTxTRMs(freq_band, tx_pol)
    # get chirp correlator and cal type for co-pol product
    copol = 2 * tx_pol
    if copol not in raw.polarizations[freq_band]:
        name = Path(raw.filename).name
        raise ValueError(f"Require co-pol ({copol}) telemetry to build "
            "transmit antenna pattern but these data are missing from "
            f"raw data file ({name}).  Consider disabling elevation "
            "antenna pattern correction by setting processing.is_enabled.eap "
            "to False in the run configuration file.")
    chp_corr, cal_type = chirpcorrelator_caltype_from_raw(
        raw, txrx_pol=copol)
    corr_tap2 = chp_corr[..., 1]
    # build TxTRM  from Tx Cal stuff w/o optional "tx_phase"
    return TxTrmInfo(pulse_times, tx_chanl, corr_tap2,
                     cal_type)


class AntennaPattern:
    """
    Convenience class for generating combined TX*RX elevation pattern for
    use in RSLC processing.

    Parameters
    ----------
    raw: Raw
        NISAR raw data (L0B) reader
    dem: DEMInterpolator
        Digital elevation model
    ant: AntennaParser
        NISAR antenna pattern object
    ins: InstrumentParser
        NISAR instrument tables (TA and AC tables)
    orbit: Orbit
        Antenna orbit ephemeris
    attitude: Attitude
        Antenna orientation
    el_lut : LUT2d, optional
        LUT2d to be used for range/azimuth to EL lookups.
        If not provided, EL will be computed on-the-fly using elaz2slantrange.
    el_spacing_min: float, default=8.72665e-5
        Min EL angle spacing in (radians) used to determine min slant range
        spacing over entire swath.
        The default is around 5 mdeg where antenna pattern magnitude and phase
        vairations expected to be less than 0.05 dB and 0.25 deg, respectively.
        This can speed up the antenna pattern computation. If None, it will be
        ignored.
    freq_band : {'A', 'B'} or None. Optional
            If none, the very first frequency band will
            be used.
    caltone_freq: float or None. Optional
        Caltone frequency in Hz.
        If None (default), it will be extracted from telemetry DRT in L0B.
    delay_ofs_dbf: float, default=-2.1474e-6
        Delay offset (seconds) in data window position of onboard DBF
        process applied to all bands and polarizations.

    """

    def __init__(self, raw: Raw, dem: DEMInterpolator,
                 ant: AntennaParser, ins: InstrumentParser,
                 orbit: Orbit, attitude: Attitude,
                 *, el_lut=None,
                 norm_weight=True,
                 el_spacing_min=8.72665e-5,
                 freq_band=None,
                 caltone_freq=None,
                 delay_ofs_dbf=-2.1474e-6):

        self.orbit = orbit.copy()
        self.attitude = attitude.copy()
        self.dem = dem
        self.norm_weight = norm_weight
        self.el_spacing_min = el_spacing_min
        self.el_lut = el_lut

        # get frequency band
        freqs = np.sort(raw.frequencies)
        if freq_band is None:
            self.freq_band = freqs[0]
        else:
            if freq_band not in freqs:
                raise ValueError(
                    f'freq_band {freq_band} is out of range {freqs}!')
            self.freq_band = freq_band
        # get all polarization for a frequency band
        self.txrx_pols = raw.polarizations[self.freq_band]
        # check if it is second band in only split spectrum scenario
        is_second_band = True
        for p in self.txrx_pols:
            is_second_band &= _is_product_from_second_band(
                raw, freq_band=freq_band, txrx_pol=p)
        self._is_second_band = is_second_band
        log.info(
            f'Whether frequency band "{freq_band}" is the second band of '
            f'SSP -> {self._is_second_band}'
        )
        # comput all RX channel imbalances over all
        # txrx pols of a desired frequency band.
        # This RX imbalanced is basically LNA/CALTONE ratio.
        self.rx_imb = compute_all_rx_channel_imbalances_from_l0b(
            raw,
            freq_band=self.freq_band,
            caltone_freq=caltone_freq
        )
        # Parse ref epoch, pulse time, slant range, orbit and attitude from Raw
        # Except for quad-pol, pulse time is the same for all TX pols.
        # In case of quad-pol the time offset is half single-pol PRF and thus
        # shouldn't affect the time index finding process below, otherwise,
        # two sets of pulse time is required in case of quad-pol!
        self.reference_epoch, self.pulse_times = raw.getPulseTimes(
            self.freq_band)

        # Harmonize epochs.  Already made copies above, so not modifying input.
        self.orbit.update_reference_epoch(self.reference_epoch)
        self.attitude.update_reference_epoch(self.reference_epoch)

        # Sampling rate in (Hz) for range window parameters RD/WD/WL in
        # NISAR case, assumed same on all channels.  This is only different
        # from 240 MHz for simulated data.
        self.fs_win = raw.getSampleRateDBF(self.freq_band)

        # parse active RX channels and fs_ta which are polarization
        # independent!
        txrx_pol = self.txrx_pols[0]
        self.rx_chanl = raw.getListOfRxTRMs(self.freq_band, txrx_pol)
        self.fs_ta = ins.sampling_rate_ta(txrx_pol[1])

        # Parse DBF-related RD/WD/WL, time-to-angle(TA) and angle-to-coeffs(AC)
        # tables to be used for Rx DBF pattern.
        rd_all, wd_all, wl_all = dict(), dict(), dict()
        self.finder = dict()

        # get RD/WD/WL for all unique RX polarizations
        # Loop over all pols. Assume RD/WD/WL are the same for all
        # freqs/pols that have the same RX polarization.
        for txrx_pol in self.txrx_pols:
            rxpol = txrx_pol[1]
            if rxpol in rd_all:
                continue
            rd_all[rxpol], wd_all[rxpol], wl_all[rxpol] = raw.getRdWdWl(
                self.freq_band, txrx_pol)
            self.finder[rxpol] = TimingFinder(self.pulse_times, rd_all[rxpol],
                                              wd_all[rxpol], wl_all[rxpol])
            # Get range delay offset for band B in split-spectrum to
            # correct RDs @ `self.fs_win` used in forming RX DBF pattern.
            # This will account for delay after onboard DBF due to
            # both the first pulsewidth in sequential TX chirps
            # as well as the difference in filter group delays.
            tm_delay = range_delay_sequential_tx_from_raw(
                raw, self.freq_band, txrx_pol)
            tm_delay += delay_ofs_dbf
            n_samp_delay = round(tm_delay * self.fs_win)
            if n_samp_delay != 0:
                log.info(
                    f'RD of RxDBF for band={self.freq_band} & pol={txrx_pol} '
                    f'is corrected by {tm_delay * 1e6:.3f} (usec) or '
                    f'equivalently # {n_samp_delay} samples @ '
                    f'{self.fs_win * 1e-6} (MHz)!'
                )
                rd_all[rxpol][...] = rd_all[rxpol].astype(int) + n_samp_delay

        # build RxTRMs  and the first RxDBF for all possible RX
        # linear polarizations
        self.rx_trm = dict()
        self.rx_dbf = dict()
        self.el_pat_rx = dict()
        self.ta_switch = dict()
        self.dbf_coef = dict()
        self.ela_dbf = dict()
        self.channel_adj_fact_rx = dict()
        rx_pols = {pol[1] for pol in self.txrx_pols}
        for nn, rx_p in enumerate(rx_pols):

            # fetch RX channel adjustment complex factors from
            # instrument file per RX pol.
            self.channel_adj_fact_rx[rx_p] = ins.channel_adjustment_factors_rx(
                rx_p, is_second_band=self._is_second_band)

            # get rx el-cut patterns
            self.el_pat_rx[rx_p] = ant.el_cut_all(rx_p)

            # get instrument DBF tables
            self.ta_switch[rx_p] = ins.get_time2angle(rx_p)
            self.dbf_coef[rx_p] = ins.get_angle2coef(rx_p)
            self.ela_dbf[rx_p] = ins.el_angles_ac(rx_p)

            # build RxTRM object for the very first pulse
            self.rx_trm[rx_p] = RxTrmInfo(
                self.pulse_times, self.rx_chanl, rd_all[rx_p][0],
                wd_all[rx_p][0], wl_all[rx_p][0], self.dbf_coef[rx_p],
                self.ta_switch[rx_p], self.ela_dbf[rx_p], self.fs_win,
                self.fs_ta)

            # construct RX DBF object
            if nn == 0:
                # for the first pol use min EL spacing to determine
                # min slant range spacing
                self.rx_dbf[rx_p] = RxDBF(
                    self.orbit, self.attitude, self.dem, self.el_pat_rx[rx_p],
                    self.rx_trm[rx_p], self.reference_epoch,
                    el_lut=self.el_lut,
                    norm_weight=self.norm_weight,
                    el_spacing_min=self.el_spacing_min,
                )
                self.rg_spacing_min = self.rx_dbf[rx_p].rg_spacing_min
            else:
                self.rx_dbf[rx_p] = RxDBF(
                    self.orbit, self.attitude, self.dem, self.el_pat_rx[rx_p],
                    self.rx_trm[rx_p], self.reference_epoch,
                    el_lut=self.el_lut,
                    norm_weight=self.norm_weight,
                    rg_spacing_min=self.rg_spacing_min,
                )

        # build all TxBMFs for all possible TX linear polarizations
        # in case of compact pol, both H and V are taken into account.
        self.tx_bmf = dict()
        self.channel_adj_fact_tx = dict()
        tx_pols = set(pol[0] for pol in self.txrx_pols)

        for tx_p in tx_pols:
            # build Tx TRM
            # Note that in QD and QQ modes the subbands may have different TX
            # frequencies.  Need to make sure raw data queries have consistent
            # pairings of freq band and TX pol.
            for tx_band, pols in raw.polarizations.items():
                if tx_p in {pol[0] for pol in pols}:
                    tx_trm = build_tx_trm(raw, self.pulse_times, tx_band, tx_p)
                    break
            else:
                assert False, f"couldn't find freq_id for tx_pol={tx_p}"

            if tx_p in {"L", "R"}:
                tx_pols_lin = ["H", "V"]
            else:
                tx_pols_lin = [tx_p]

            for tx_lp in tx_pols_lin:
                # fetch TX channel adjustment complex factors from
                # instrument file per TX linear pol.
                self.channel_adj_fact_tx[tx_lp] = (
                    ins.channel_adjustment_factors_tx(
                        tx_lp, is_second_band=self._is_second_band)
                )

                # get tx el-cut patterns
                el_pat_tx = ant.el_cut_all(tx_lp)

                # construct TX BMF object
                self.tx_bmf[tx_lp] = TxBMF(
                    self.orbit, self.attitude, self.dem, el_pat_tx, tx_trm,
                    self.reference_epoch,
                    el_lut=self.el_lut, norm_weight=self.norm_weight,
                    rg_spacing_min=self.rg_spacing_min)
                # now apply scalar that track total TX power variation
                # over time per polarization only when norm_weight=True!
                # The phase part (common phase among all TX channels) that is
                # related to common components such as waveform generator and
                # synthesizer is ignored given it is already taken into on RX
                # side via BYPASS CAL as part of RX channel imbalance.
                # Assuming linearly-polarized Co-pol channel which carries
                # proper HPA cal data exists.
                if self.norm_weight:
                    txrx_pol = 2 * tx_lp
                    if txrx_pol not in self.txrx_pols:
                        log.warning(
                            f'Co-pol {txrx_pol} does not exist for computing '
                            'HPA scalar per linear pol! Tx power scaling '
                            'will be skipped!')
                    else:  # linear co-pol does exist, compute TX scalar
                        hpa_avg, _ = compute_true_peak_correlator(
                            raw=raw,
                            txrx_pol=txrx_pol,
                            calpath_type=CalPath.HPA,
                            fixed_delay_phase=True,
                        )
                        # compute average power to get amplitude scalar to be
                        # applied to TX channel adjustment factors (imbalances)
                        # for simply active TX channels.
                        if hpa_avg is not None:
                            idx_tx_active = np.asarray(tx_trm.channels) - 1
                            hpa_scalar = 1 / HCAL_NORM * np.sqrt(
                                np.nanmean(np.abs(hpa_avg[idx_tx_active]) ** 2)
                            )
                            if hpa_scalar > 0:
                                if self.channel_adj_fact_tx[tx_lp] is None:
                                    self.channel_adj_fact_tx[tx_lp] = np.ones(
                                        idx_tx_active.size, dtype='c16')
                                self.channel_adj_fact_tx[tx_lp] = (
                                    hpa_scalar *
                                    self.channel_adj_fact_tx[tx_lp]
                                )

    def form_pattern(self, tseq, slant_range: Linspace,
                     nearest: bool = False, txrx_pols=None):
        """
        Get the two-way antenna pattern at a given time and set of ranges for
        either all or specified polarization combinations if Tx/Rx pols are
        provided.

        Parameters
        ----------
        tseq: float or np.ndarray
            Azimuth times in seconds (since same epoch as pulse_times)
        slant_range: isce3.core.Linspace
            Range vector (in meters)
        nearest : bool
            For `nearest=False` and `pulse_times[i] <= t < pulse_times[i+1]`
            then `i` will be returned (e.g., a floor operation).  If
            `nearest=True` then return the closer of the two (e.g., a round
            operation).
        txrx_pols : Optional[Iterable[str]]
            List of TxRx pols to use. Default is all available pols.

        Returns
        -------
        dict
            Two-way complex antenna patterns as a function of range bin
            over either all or specified TxRx polarization products.
            The format of dict is {pol: np.ndarray[complex]}.
        """
        if txrx_pols is None:
            txrx_pols = self.txrx_pols
        elif not set(txrx_pols).issubset(self.txrx_pols):
            raise ValueError(f"Specified txrx_pols {txrx_pols} is out of "
                             f"available pols {self.txrx_pols}!")

        tseq = np.atleast_1d(tseq)
        # form one-way RX patterns for all linear pols
        rx_dbf_pat = dict()
        for txrx_pol in txrx_pols:
            rxp = txrx_pol[1]
            # combine channel adjustment from both internally computed
            # RX imbalance (LNA/CALTONE) and secondary correction from
            # input INST HDF5 product
            channel_adj_fact_rx = (
                self.rx_imb[self.freq_band, txrx_pol].lna_caltone_ratio)
            if self.channel_adj_fact_rx[rxp] is not None:
                channel_adj_fact_rx = channel_adj_fact_rx * np.asarray(
                    self.channel_adj_fact_rx[rxp])

            # Split up provided timespan into groups with the same range timing
            # (Adding one because get_pulse_index uses floor but we want ceil)
            change_indices = [
                get_pulse_index(tseq, t) + 1 for t in self.finder[rxp].time_changes
                if t > tseq[0] and t < tseq[-1]
            ]
            tgroups = np.split(tseq, change_indices)

            # Running start-index of tgroup within entire tspan
            i0 = 0
            for tgroup in tgroups:
                t = tgroup[0]
                rd, wd, wl = self.finder[rxp].get_dbf_timing(t)

                log.info(f'Updating {rxp}-pol RX antenna pattern because'
                         ' change in RD/WD/WL')

                self.rx_trm[rxp] = RxTrmInfo(
                    self.pulse_times, self.rx_chanl, rd, wd, wl,
                    self.dbf_coef[rxp], self.ta_switch[rxp], self.ela_dbf[rxp],
                    self.fs_win, self.fs_ta)

                self.rx_dbf[rxp] = RxDBF(
                    self.orbit, self.attitude, self.dem, self.el_pat_rx[rxp],
                    self.rx_trm[rxp], self.reference_epoch,
                    el_lut=self.el_lut,
                    norm_weight=self.rx_dbf[rxp].norm_weight)

                pat = self.rx_dbf[rxp].form_pattern(
                    tgroup, slant_range,
                    channel_adj_factors=channel_adj_fact_rx
                )
                # Initialize the pattern array so we can slice this
                # range timing group into it
                # TODO move this outside the loop for clarity?
                if rxp not in rx_dbf_pat:
                    rx_dbf_pat[rxp] = np.empty((len(tseq), slant_range.size),
                                               dtype=np.complex64)

                # Slice it into the full array, and
                # bump up the index for the next slice
                iend = i0 + len(tgroup)
                rx_dbf_pat[rxp][i0:iend] = pat
                i0 = iend

        # form one-way TX patterns for all TX pols
        tx_bmf_pat = defaultdict(
            lambda: np.empty((len(tseq), slant_range.size),
                             dtype=np.complex64)
        )
        for tx_pol in {pol[0] for pol in txrx_pols}:
            if tx_pol == "L":
                tx_bmf_pat[tx_pol] = (
                    self.tx_bmf['H'].form_pattern(
                        tseq, slant_range, nearest=nearest,
                        channel_adj_factors=self.channel_adj_fact_tx['H']) +
                    1j * self.tx_bmf['V'].form_pattern(
                        tseq, slant_range, nearest=nearest,
                        channel_adj_factors=self.channel_adj_fact_tx['V'])
                ).astype(np.complex64)

            elif tx_pol == "R":
                tx_bmf_pat[tx_pol] = (
                    self.tx_bmf['H'].form_pattern(
                        tseq, slant_range, nearest=nearest,
                        channel_adj_factors=self.channel_adj_fact_tx['H']) -
                    1j * self.tx_bmf['V'].form_pattern(
                        tseq, slant_range, nearest=nearest,
                        channel_adj_factors=self.channel_adj_fact_tx['V'])
                ).astype(np.complex64)

            else:  # other non-compact pol types
                adj = self.channel_adj_fact_tx[tx_pol]
                tx_bmf_pat[tx_pol] = self.tx_bmf[tx_pol].form_pattern(
                    tseq, slant_range, nearest=nearest, channel_adj_factors=adj
                ).astype(np.complex64)

        # build two-way pattern for all unique TxRx products obtained from all
        # freq bands
        pat2w = dict()
        for pol in txrx_pols:
            tx_p, rx_p = pol[0], pol[1]
            pat2w[pol] = np.squeeze(tx_bmf_pat[tx_p] * rx_dbf_pat[rx_p])

        return pat2w
