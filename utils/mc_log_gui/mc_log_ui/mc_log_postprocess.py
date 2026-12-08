# -*- coding: utf-8 -*-

#
# Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
#

import math
import re
from PyQt5 import QtCore, QtGui, QtWidgets
import matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)
import numpy as np

try:
    from scipy import signal as sp_signal
    from scipy import ndimage as sp_ndimage

    HAS_SCIPY = True
except ImportError:
    sp_signal = None
    sp_ndimage = None
    HAS_SCIPY = False


def _fill_nans(y):
    """Linearly interpolate NaN/inf values for filtering/FFT, returning (filled, nan_mask)."""
    y = np.asarray(y, dtype=float)
    nan_mask = ~np.isfinite(y)
    if not np.any(nan_mask):
        return y.copy(), nan_mask
    valid = ~nan_mask
    if not np.any(valid):
        return np.zeros_like(y), nan_mask
    idx = np.arange(len(y))
    filled = y.copy()
    filled[nan_mask] = np.interp(idx[nan_mask], idx[valid], y[valid])
    return filled, nan_mask


def _estimate_dt(t):
    """Estimate sampling period dt from time vector t."""
    t = np.asarray(t, dtype=float)
    valid = np.isfinite(t)
    if np.sum(valid) < 2:
        return 1e-3
    diffs = np.diff(t[valid])
    pos = diffs[diffs > 0]
    if len(pos) == 0:
        return 1e-3
    return float(np.median(pos))


def _ensure_odd(n, minimum=3):
    n = max(int(n), minimum)
    if n % 2 == 0:
        n += 1
    return n


def apply_filter(y, dt, filter_type, params):
    """Apply a filter to 1D array y sampled at period dt."""
    filled, nan_mask = _fill_nans(y)
    n = len(filled)
    if n < 4:
        return y.copy()
    fs = 1.0 / dt
    nyq = 0.5 * fs

    if filter_type in ("Butterworth Low-pass", "Butterworth High-pass", "Butterworth Band-pass"):
        if not HAS_SCIPY:
            raise RuntimeError("SciPy is required for Butterworth filters")
        order = int(params.get("order", 4))
        if filter_type == "Butterworth Low-pass":
            fc = min(max(float(params.get("cutoff", 10.0)), 1e-6), nyq * 0.999)
            sos = sp_signal.butter(order, fc / nyq, btype="low", output="sos")
        elif filter_type == "Butterworth High-pass":
            fc = min(max(float(params.get("cutoff", 1.0)), 1e-6), nyq * 0.999)
            sos = sp_signal.butter(order, fc / nyq, btype="high", output="sos")
        else:
            f_lo = min(max(float(params.get("cutoff_low", 1.0)), 1e-6), nyq * 0.998)
            f_hi = min(max(float(params.get("cutoff_high", 20.0)), f_lo * 1.01), nyq * 0.999)
            sos = sp_signal.butter(order, [f_lo / nyq, f_hi / nyq], btype="band", output="sos")
        out = sp_signal.sosfiltfilt(sos, filled)

    elif filter_type == "Savitzky-Golay":
        if not HAS_SCIPY:
            raise RuntimeError("SciPy is required for Savitzky-Golay filter")
        poly = int(params.get("polyorder", 3))
        win = _ensure_odd(params.get("window", 21), minimum=poly + 2)
        if win > n:
            win = n if n % 2 == 1 else n - 1
            poly = min(poly, win - 1)
        out = sp_signal.savgol_filter(filled, window_length=win, polyorder=poly)

    elif filter_type == "Moving Average":
        win = max(1, min(int(params.get("window", 11)), n))
        kernel = np.ones(win, dtype=float) / float(win)
        pad_left = win // 2
        pad_right = win - 1 - pad_left
        padded = np.pad(filled, (pad_left, pad_right), mode="edge")
        out = np.convolve(padded, kernel, mode="valid")

    elif filter_type == "Median Filter":
        win = _ensure_odd(params.get("window", 11), minimum=3)
        if win > n:
            win = n if n % 2 == 1 else max(1, n - 1)
        if HAS_SCIPY:
            out = sp_signal.medfilt(filled, kernel_size=win)
        else:
            pad = win // 2
            padded = np.pad(filled, pad, mode="edge")
            out = np.array([np.median(padded[i : i + win]) for i in range(n)])

    elif filter_type == "Exponential Moving Average (EMA)":
        alpha = min(max(float(params.get("alpha", 0.1)), 1e-6), 1.0)
        out = np.empty_like(filled)
        out[0] = filled[0]
        one_minus = 1.0 - alpha
        for i in range(1, n):
            out[i] = alpha * filled[i] + one_minus * out[i - 1]
    else:
        out = filled.copy()

    out[nan_mask] = np.nan
    return out


def match_integral(y_orig, y_filt, t):
    """Adjust y_filt so its trapezoidal integral over t matches y_orig's integral.
    Uses multiplicative scaling (preserving zero baselines/impulses) when the filtered
    integral is non-zero, falling back to a constant offset otherwise."""
    y_orig = np.asarray(y_orig, dtype=float)
    y_filt = np.asarray(y_filt, dtype=float)
    t = np.asarray(t, dtype=float)
    valid = np.isfinite(y_orig) & np.isfinite(y_filt) & np.isfinite(t)
    if np.sum(valid) < 2:
        return y_filt
    tv = t[valid]
    int_orig = float(np.trapz(y_orig[valid], tv))
    int_filt = float(np.trapz(y_filt[valid], tv))
    out = y_filt.copy()
    if abs(int_filt) > 1e-12:
        out = out * (int_orig / int_filt)
    else:
        span = float(tv[-1] - tv[0])
        if abs(span) > 1e-12:
            out = out + (int_orig - int_filt) / span
    return out


def apply_derivative(y, t, dt, order, method, params):
    """Compute 1st or 2nd derivative of y using the selected method."""
    filled, nan_mask = _fill_nans(y)
    n = len(filled)
    if n < 3:
        return np.zeros_like(filled)

    if method == "Central difference (np.gradient)":
        out = np.gradient(filled, dt)
        if order == 2:
            out = np.gradient(out, dt)

    elif method == "Forward difference":
        d1 = np.empty_like(filled)
        d1[:-1] = np.diff(filled) / dt
        d1[-1] = d1[-2]
        if order == 1:
            out = d1
        else:
            d2 = np.empty_like(filled)
            d2[:-1] = np.diff(d1) / dt
            d2[-1] = d2[-2]
            out = d2

    elif method == "Backward difference":
        d1 = np.empty_like(filled)
        d1[1:] = np.diff(filled) / dt
        d1[0] = d1[1]
        if order == 1:
            out = d1
        else:
            d2 = np.empty_like(filled)
            d2[1:] = np.diff(d1) / dt
            d2[0] = d2[1]
            out = d2

    elif method == "Savitzky-Golay derivative":
        if not HAS_SCIPY:
            raise RuntimeError("SciPy is required for Savitzky-Golay derivative")
        poly = max(int(params.get("polyorder", 3)), order)
        win = _ensure_odd(params.get("window", 21), minimum=poly + 2)
        if win > n:
            win = n if n % 2 == 1 else n - 1
            poly = min(poly, win - 1)
        out = sp_signal.savgol_filter(
            filled, window_length=win, polyorder=poly, deriv=order, delta=dt
        )

    elif method == "Gaussian-smoothed derivative":
        sigma = max(float(params.get("sigma", 5.0)), 0.1)
        if HAS_SCIPY:
            out = sp_ndimage.gaussian_filter1d(filled, sigma=sigma, order=order) / (
                dt**order
            )
        else:
            radius = max(1, int(4.0 * sigma))
            x = np.arange(-radius, radius + 1, dtype=float)
            kernel = np.exp(-0.5 * (x / sigma) ** 2)
            kernel /= np.sum(kernel)
            padded = np.pad(filled, radius, mode="edge")
            smoothed = np.convolve(padded, kernel, mode="valid")
            out = np.gradient(smoothed, dt)
            if order == 2:
                out = np.gradient(out, dt)
    else:
        out = np.gradient(filled, dt)
        if order == 2:
            out = np.gradient(out, dt)

    out[nan_mask] = np.nan
    return out


def compute_fft(y, dt, window_name="Hann", remove_dc=True, scale="Magnitude"):
    """Compute one-sided FFT (freqs, spectrum) of 1D signal y."""
    filled, _ = _fill_nans(y)
    n = len(filled)
    if n < 2:
        return np.array([0.0]), np.array([0.0])
    sig = filled - np.mean(filled) if remove_dc else filled.copy()

    if window_name == "Hann":
        w = np.hanning(n)
    elif window_name == "Hamming":
        w = np.hamming(n)
    elif window_name == "Blackman":
        w = np.blackman(n)
    else:
        w = np.ones(n)

    w_sum = np.sum(w)
    sig_w = sig * w
    freqs = np.fft.rfftfreq(n, d=dt)
    fft_vals = np.fft.rfft(sig_w)
    mag = (2.0 / w_sum) * np.abs(fft_vals)
    mag[0] *= 0.5

    if scale == "Power (dB)":
        spec = 20.0 * np.log10(np.maximum(mag, 1e-12))
    elif scale == "PSD":
        fs = 1.0 / dt
        spec = (np.abs(fft_vals) ** 2) / (fs * np.sum(w**2))
        if len(spec) > 2:
            spec[1:-1] *= 2.0
    else:
        spec = mag

    return freqs, spec


def apply_norm(y, extra_signals):
    """Compute Euclidean norm sqrt(y^2 + sum(s^2 for s in extra_signals))."""
    sq = np.asarray(y, dtype=float) ** 2
    for sig in extra_signals:
        if sig is None:
            continue
        arr = np.asarray(sig, dtype=float)
        n = min(len(sq), len(arr))
        sq[:n] = sq[:n] + arr[:n] ** 2
    return np.sqrt(sq)


def apply_subtract(y, other):
    """Subtract another signal array from y."""
    y = np.asarray(y, dtype=float)
    other = np.asarray(other, dtype=float)
    n = min(len(y), len(other))
    out = np.full_like(y, np.nan)
    out[:n] = y[:n] - other[:n]
    return out


def apply_scale(y, factor):
    """Multiply y by a constant scale factor."""
    return np.asarray(y, dtype=float) * float(factor)


class MCPostProcessTab(QtWidgets.QWidget):
    """Interactive signal post-processing tab: Filtering, Derivatives, Norm, Subtract, Scale, and FFT."""

    def __init__(self, parent, data, signal_key, x_key="t", source_tab=None, side=0):
        super(MCPostProcessTab, self).__init__(parent)
        self.data = data
        self.signal_key = signal_key
        self.x_key = x_key if x_key in data else "t"
        self.source_tab = source_tab
        self.side = side

        self.t = np.asarray(self.data[self.x_key], dtype=float)
        self.original_y = np.asarray(self.data[self.signal_key], dtype=float).copy()
        self.working_y = self.original_y.copy()
        self.preview_y = self.original_y.copy()
        self.dt = _estimate_dt(self.t)
        self.fs = 1.0 / self.dt
        self.history = []
        self._ax_time = None
        self._ax_time2 = None
        self._ax_fft = None
        self._updating_fft = False
        self._hover_bg = None
        self._hover_marker = None
        self._hover_pick_radius = 8

        self._numeric_keys = sorted(
            k
            for k in self.data.keys()
            if len(self.data[k]) > 0 and not isinstance(self.data[k][0], str)
        )

        self._setupUi()
        self._updatePreview()

    def _defaultOutputName(self):
        base = "{}_edited".format(self.signal_key)
        if base not in self.data:
            return base
        idx = 2
        while "{}_{}".format(base, idx) in self.data:
            idx += 1
        return "{}_{}".format(base, idx)

    def _setupUi(self):
        mainLayout = QtWidgets.QHBoxLayout(self)
        mainLayout.setContentsMargins(4, 4, 4, 4)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        mainLayout.addWidget(splitter)

        # ── Left control panel (horizontally resizable via splitter) ─────────
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(210)
        ctrlWidget = QtWidgets.QWidget()
        ctrlLayout = QtWidgets.QVBoxLayout(ctrlWidget)
        ctrlLayout.setContentsMargins(6, 6, 6, 6)
        ctrlLayout.setSpacing(6)

        def compactForm(form):
            form.setContentsMargins(6, 6, 6, 6)
            form.setVerticalSpacing(4)
            form.setHorizontalSpacing(6)
            return form

        # Info box
        infoGroup = QtWidgets.QGroupBox("Signal Info")
        infoForm = compactForm(QtWidgets.QFormLayout(infoGroup))
        sigLabel = QtWidgets.QLabel(self.signal_key)
        sigLabel.setWordWrap(True)
        infoForm.addRow("Signal:", sigLabel)
        infoForm.addRow("Samples:", QtWidgets.QLabel(str(len(self.original_y))))
        infoForm.addRow("Rate:", QtWidgets.QLabel("{:.2f} Hz ({:.4g} s)".format(self.fs, self.dt)))
        ctrlLayout.addWidget(infoGroup)

        # Operation mode selector
        opGroup = QtWidgets.QGroupBox("Operation")
        opLayout = QtWidgets.QVBoxLayout(opGroup)
        opLayout.setContentsMargins(6, 6, 6, 6)
        opLayout.setSpacing(5)
        self.modeCombo = QtWidgets.QComboBox()
        self.modeCombo.addItems(
            [
                "Filter",
                "Derivative",
                "Norm",
                "Subtract signal",
                "Scale",
                "FFT Only (Inspect)",
            ]
        )
        self.modeCombo.currentIndexChanged.connect(self._onModeChanged)
        opLayout.addWidget(self.modeCombo)

        self.paramStack = QtWidgets.QStackedWidget()
        opLayout.addWidget(self.paramStack)

        # -- Page 0: Filter controls --
        filterPage = QtWidgets.QWidget()
        fForm = compactForm(QtWidgets.QFormLayout(filterPage))
        self.filterTypeCombo = QtWidgets.QComboBox()
        self.filterTypeCombo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.filterTypeCombo.setMinimumContentsLength(12)
        self.filterTypeCombo.addItems(
            [
                "Butterworth Low-pass",
                "Butterworth High-pass",
                "Butterworth Band-pass",
                "Savitzky-Golay",
                "Moving Average",
                "Median Filter",
                "Exponential Moving Average (EMA)",
            ]
        )
        self.filterTypeCombo.currentIndexChanged.connect(self._updateFilterVisibility)
        self.filterTypeCombo.currentIndexChanged.connect(self._updatePreview)
        fForm.addRow("Type:", self.filterTypeCombo)

        nyq = max(0.5 * self.fs, 1.0)
        self.cutoffSpin = QtWidgets.QDoubleSpinBox()
        self.cutoffSpin.setMaximumWidth(130)
        self.cutoffSpin.setRange(0.01, nyq * 0.99)
        self.cutoffSpin.setDecimals(2)
        self.cutoffSpin.setValue(min(10.0, nyq * 0.2))
        self.cutoffSpin.setSuffix(" Hz")
        self.cutoffSpin.valueChanged.connect(self._updatePreview)
        self.cutoffLabel = QtWidgets.QLabel("Cutoff:")
        fForm.addRow(self.cutoffLabel, self.cutoffSpin)

        self.cutoffHighSpin = QtWidgets.QDoubleSpinBox()
        self.cutoffHighSpin.setMaximumWidth(130)
        self.cutoffHighSpin.setRange(0.02, nyq * 0.99)
        self.cutoffHighSpin.setDecimals(2)
        self.cutoffHighSpin.setValue(min(25.0, nyq * 0.4))
        self.cutoffHighSpin.setSuffix(" Hz")
        self.cutoffHighSpin.valueChanged.connect(self._updatePreview)
        self.cutoffHighLabel = QtWidgets.QLabel("High cut:")
        fForm.addRow(self.cutoffHighLabel, self.cutoffHighSpin)

        self.orderSpin = QtWidgets.QSpinBox()
        self.orderSpin.setMaximumWidth(130)
        self.orderSpin.setRange(1, 10)
        self.orderSpin.setValue(4)
        self.orderSpin.valueChanged.connect(self._updatePreview)
        self.orderLabel = QtWidgets.QLabel("Order:")
        fForm.addRow(self.orderLabel, self.orderSpin)

        self.windowSpin = QtWidgets.QSpinBox()
        self.windowSpin.setMaximumWidth(130)
        self.windowSpin.setRange(3, 10001)
        self.windowSpin.setSingleStep(2)
        self.windowSpin.setValue(21)
        self.windowSpin.valueChanged.connect(self._updatePreview)
        self.windowLabel = QtWidgets.QLabel("Window:")
        fForm.addRow(self.windowLabel, self.windowSpin)

        self.polySpin = QtWidgets.QSpinBox()
        self.polySpin.setMaximumWidth(130)
        self.polySpin.setRange(1, 9)
        self.polySpin.setValue(3)
        self.polySpin.valueChanged.connect(self._updatePreview)
        self.polyLabel = QtWidgets.QLabel("Poly order:")
        fForm.addRow(self.polyLabel, self.polySpin)

        self.alphaSpin = QtWidgets.QDoubleSpinBox()
        self.alphaSpin.setMaximumWidth(130)
        self.alphaSpin.setRange(0.0001, 1.0)
        self.alphaSpin.setDecimals(4)
        self.alphaSpin.setSingleStep(0.05)
        self.alphaSpin.setValue(0.1)
        self.alphaSpin.valueChanged.connect(self._updatePreview)
        self.alphaLabel = QtWidgets.QLabel("Alpha:")
        fForm.addRow(self.alphaLabel, self.alphaSpin)

        self.preserveIntegralCheck = QtWidgets.QCheckBox("Preserve integral (∫y dt)")
        self.preserveIntegralCheck.setChecked(False)
        self.preserveIntegralCheck.setToolTip(
            "Scale the filtered output so its time integral matches the input signal"
        )
        self.preserveIntegralCheck.toggled.connect(self._updatePreview)
        fForm.addRow(self.preserveIntegralCheck)

        self.paramStack.addWidget(filterPage)

        # -- Page 1: Derivative controls --
        derivPage = QtWidgets.QWidget()
        dForm = compactForm(QtWidgets.QFormLayout(derivPage))
        self.derivOrderCombo = QtWidgets.QComboBox()
        self.derivOrderCombo.addItems(["1st (dy/dt)", "2nd (d²y/dt²)"])
        self.derivOrderCombo.currentIndexChanged.connect(self._updatePreview)
        dForm.addRow("Order:", self.derivOrderCombo)

        self.derivMethodCombo = QtWidgets.QComboBox()
        self.derivMethodCombo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.derivMethodCombo.setMinimumContentsLength(12)
        self.derivMethodCombo.addItems(
            [
                "Central difference (np.gradient)",
                "Forward difference",
                "Backward difference",
                "Savitzky-Golay derivative",
                "Gaussian-smoothed derivative",
            ]
        )
        self.derivMethodCombo.currentIndexChanged.connect(self._updateDerivVisibility)
        self.derivMethodCombo.currentIndexChanged.connect(self._updatePreview)
        dForm.addRow("Method:", self.derivMethodCombo)

        self.derivWindowSpin = QtWidgets.QSpinBox()
        self.derivWindowSpin.setMaximumWidth(130)
        self.derivWindowSpin.setRange(5, 10001)
        self.derivWindowSpin.setSingleStep(2)
        self.derivWindowSpin.setValue(21)
        self.derivWindowSpin.valueChanged.connect(self._updatePreview)
        self.derivWindowLabel = QtWidgets.QLabel("Window:")
        dForm.addRow(self.derivWindowLabel, self.derivWindowSpin)

        self.derivPolySpin = QtWidgets.QSpinBox()
        self.derivPolySpin.setMaximumWidth(130)
        self.derivPolySpin.setRange(2, 9)
        self.derivPolySpin.setValue(3)
        self.derivPolySpin.valueChanged.connect(self._updatePreview)
        self.derivPolyLabel = QtWidgets.QLabel("Poly order:")
        dForm.addRow(self.derivPolyLabel, self.derivPolySpin)

        self.derivSigmaSpin = QtWidgets.QDoubleSpinBox()
        self.derivSigmaSpin.setMaximumWidth(130)
        self.derivSigmaSpin.setRange(0.1, 1000.0)
        self.derivSigmaSpin.setDecimals(2)
        self.derivSigmaSpin.setValue(5.0)
        self.derivSigmaSpin.valueChanged.connect(self._updatePreview)
        self.derivSigmaLabel = QtWidgets.QLabel("Sigma:")
        dForm.addRow(self.derivSigmaLabel, self.derivSigmaSpin)

        self.paramStack.addWidget(derivPage)

        # -- Page 2: Norm controls --
        normPage = QtWidgets.QWidget()
        nForm = compactForm(QtWidgets.QFormLayout(normPage))
        nForm.addRow(QtWidgets.QLabel("sqrt(current² + sig2² + sig3²)"))
        norm_choices = ["(None)"] + self._numeric_keys
        self.normSig2Combo = QtWidgets.QComboBox()
        self.normSig2Combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.normSig2Combo.setMinimumContentsLength(12)
        self.normSig2Combo.addItems(norm_choices)
        self.normSig3Combo = QtWidgets.QComboBox()
        self.normSig3Combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.normSig3Combo.setMinimumContentsLength(12)
        self.normSig3Combo.addItems(norm_choices)

        siblings = self._detectSiblingAxes()
        if len(siblings) >= 1 and siblings[0] in norm_choices:
            self.normSig2Combo.setCurrentText(siblings[0])
        if len(siblings) >= 2 and siblings[1] in norm_choices:
            self.normSig3Combo.setCurrentText(siblings[1])

        self.normSig2Combo.currentIndexChanged.connect(self._updatePreview)
        self.normSig3Combo.currentIndexChanged.connect(self._updatePreview)
        nForm.addRow("Signal 2:", self.normSig2Combo)
        nForm.addRow("Signal 3:", self.normSig3Combo)
        self.paramStack.addWidget(normPage)

        # -- Page 3: Subtract signal controls --
        subPage = QtWidgets.QWidget()
        sForm = compactForm(QtWidgets.QFormLayout(subPage))
        self.subFilterEdit = QtWidgets.QLineEdit()
        self.subFilterEdit.setPlaceholderText("Filter signal list...")
        self.subFilterEdit.setClearButtonEnabled(True)
        self.subFilterEdit.textChanged.connect(self._filterSubtractCombo)
        sForm.addRow("Search:", self.subFilterEdit)
        self.subSigCombo = QtWidgets.QComboBox()
        self.subSigCombo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.subSigCombo.setMinimumContentsLength(12)
        self.subSigCombo.addItems(self._numeric_keys)
        self.subSigCombo.currentIndexChanged.connect(self._updatePreview)
        sForm.addRow("Subtract:", self.subSigCombo)
        self.paramStack.addWidget(subPage)

        # -- Page 4: Scale controls --
        scalePage = QtWidgets.QWidget()
        scLayout = QtWidgets.QVBoxLayout(scalePage)
        scLayout.setContentsMargins(6, 6, 6, 6)
        scLayout.setSpacing(4)
        scForm = compactForm(QtWidgets.QFormLayout())
        self.scaleEdit = QtWidgets.QLineEdit("1.0")
        self.scaleEdit.setMaximumWidth(130)
        self.scaleEdit.setValidator(QtGui.QDoubleValidator())
        self.scaleEdit.textChanged.connect(self._updatePreview)
        scForm.addRow("Factor:", self.scaleEdit)
        scLayout.addLayout(scForm)
        presetRow = QtWidgets.QHBoxLayout()
        for lbl, val in [
            ("rad→deg", 180.0 / math.pi),
            ("deg→rad", math.pi / 180.0),
            ("× -1", -1.0),
        ]:
            btn = QtWidgets.QPushButton(lbl)
            btn.clicked.connect(
                lambda checked=False, v=val: self.scaleEdit.setText("{:.8g}".format(v))
            )
            presetRow.addWidget(btn)
        scLayout.addLayout(presetRow)
        self.paramStack.addWidget(scalePage)

        # -- Page 5: FFT only info --
        fftOnlyPage = QtWidgets.QWidget()
        fftOnlyLayout = QtWidgets.QVBoxLayout(fftOnlyPage)
        fftOnlyLayout.setContentsMargins(6, 6, 6, 6)
        lbl_fft_info = QtWidgets.QLabel(
            "Configure FFT options below to inspect the frequency spectrum."
        )
        lbl_fft_info.setWordWrap(True)
        fftOnlyLayout.addWidget(lbl_fft_info)
        self.paramStack.addWidget(fftOnlyPage)

        # Pipeline buttons
        pipeBtns = QtWidgets.QHBoxLayout()
        self.commitBtn = QtWidgets.QPushButton("Commit Step")
        self.commitBtn.setToolTip("Apply current operation so you can chain another operation on top")
        self.commitBtn.clicked.connect(self._commitStep)
        pipeBtns.addWidget(self.commitBtn)

        self.resetBtn = QtWidgets.QPushButton("Reset")
        self.resetBtn.setToolTip("Reset back to the original signal")
        self.resetBtn.clicked.connect(self._resetSignal)
        pipeBtns.addWidget(self.resetBtn)
        opLayout.addLayout(pipeBtns)

        self.historyLabel = QtWidgets.QLabel("Pipeline: Original")
        self.historyLabel.setWordWrap(True)
        opLayout.addWidget(self.historyLabel)
        ctrlLayout.addWidget(opGroup)

        # FFT options box
        fftGroup = QtWidgets.QGroupBox("FFT Spectrum")
        fftForm = compactForm(QtWidgets.QFormLayout(fftGroup))
        self.showFftCheck = QtWidgets.QCheckBox("Show FFT subplot")
        self.showFftCheck.setChecked(True)
        self.showFftCheck.toggled.connect(self._redrawPlots)
        fftForm.addRow(self.showFftCheck)

        self.fftWindowCombo = QtWidgets.QComboBox()
        self.fftWindowCombo.setMaximumWidth(140)
        self.fftWindowCombo.addItems(["Hann", "Hamming", "Blackman", "None (Rectangular)"])
        self.fftWindowCombo.currentIndexChanged.connect(self._redrawPlots)
        fftForm.addRow("Window:", self.fftWindowCombo)

        self.fftScaleCombo = QtWidgets.QComboBox()
        self.fftScaleCombo.setMaximumWidth(140)
        self.fftScaleCombo.addItems(["Magnitude", "Power (dB)", "PSD"])
        self.fftScaleCombo.currentIndexChanged.connect(self._redrawPlots)
        fftForm.addRow("Scale:", self.fftScaleCombo)

        self.fftRemoveDcCheck = QtWidgets.QCheckBox("Remove DC mean")
        self.fftRemoveDcCheck.setChecked(True)
        self.fftRemoveDcCheck.toggled.connect(self._redrawPlots)
        fftForm.addRow(self.fftRemoveDcCheck)

        self.fftLogYCheck = QtWidgets.QCheckBox("Log Y-axis")
        self.fftLogYCheck.setChecked(False)
        self.fftLogYCheck.toggled.connect(self._redrawPlots)
        fftForm.addRow(self.fftLogYCheck)

        self.fftZoomWindowCheck = QtWidgets.QCheckBox("Focus FFT on zoomed time window")
        self.fftZoomWindowCheck.setChecked(False)
        self.fftZoomWindowCheck.setToolTip(
            "Compute FFT only on the samples visible in the Time Domain plot's current X-axis range"
        )
        self.fftZoomWindowCheck.toggled.connect(self._redrawPlots)
        fftForm.addRow(self.fftZoomWindowCheck)
        ctrlLayout.addWidget(fftGroup)

        # Plot display options
        self.separateAxisCheck = QtWidgets.QCheckBox("Separate Y-axis for processed signal")
        self.separateAxisCheck.setChecked(False)
        self.separateAxisCheck.toggled.connect(self._redrawPlots)
        ctrlLayout.addWidget(self.separateAxisCheck)

        lockRow = QtWidgets.QHBoxLayout()
        self.lockXCheck = QtWidgets.QCheckBox("Lock X")
        self.lockXCheck.setChecked(True)
        self.lockXCheck.setToolTip("Keep current X zoom/pan when updating parameters")
        self.lockXCheck.toggled.connect(self._redrawPlots)
        lockRow.addWidget(self.lockXCheck)
        self.lockYCheck = QtWidgets.QCheckBox("Lock Y")
        self.lockYCheck.setChecked(True)
        self.lockYCheck.setToolTip("Keep current Y zoom/pan when updating parameters")
        self.lockYCheck.toggled.connect(self._redrawPlots)
        lockRow.addWidget(self.lockYCheck)
        ctrlLayout.addLayout(lockRow)

        # Save output box
        saveGroup = QtWidgets.QGroupBox("Save Edited Signal")
        saveForm = compactForm(QtWidgets.QFormLayout(saveGroup))
        self.outputNameEdit = QtWidgets.QLineEdit(self._defaultOutputName())
        self.outputNameEdit.textChanged.connect(self._redrawPlots)
        saveForm.addRow("Name:", self.outputNameEdit)

        self.plotOnSourceCheck = QtWidgets.QCheckBox("Plot saved signal on source tab")
        self.plotOnSourceCheck.setChecked(True)
        saveForm.addRow(self.plotOnSourceCheck)

        self.saveBtn = QtWidgets.QPushButton("Add Signal to Log")
        self.saveBtn.clicked.connect(self._saveSignal)
        saveForm.addRow(self.saveBtn)

        self.statusLabel = QtWidgets.QLabel("")
        self.statusLabel.setWordWrap(True)
        saveForm.addRow(self.statusLabel)
        ctrlLayout.addWidget(saveGroup)

        ctrlLayout.addStretch(1)
        scroll.setWidget(ctrlWidget)
        splitter.addWidget(scroll)

        # ── Right plot area ──────────────────────────────────────────────────
        plotWidget = QtWidgets.QWidget(self)
        plotLayout = QtWidgets.QVBoxLayout(plotWidget)
        plotLayout.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(7, 5), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, plotWidget)
        plotLayout.addWidget(self.canvas)
        plotLayout.addWidget(self.toolbar)
        splitter.addWidget(plotWidget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([270, 900])

        # Hover picker tooltip + mpl connections
        self._hover_tooltip = QtWidgets.QLabel(self.canvas)
        self._hover_tooltip.setStyleSheet(
            "QLabel { background-color: rgba(40, 40, 40, 220); color: white;"
            " border: 1px solid #888; border-radius: 4px; padding: 4px 6px;"
            " font-size: 11px; }"
        )
        self._hover_tooltip.setAlignment(QtCore.Qt.AlignLeft)
        self._hover_tooltip.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self._hover_tooltip.hide()

        self.canvas.mpl_connect("draw_event", self._onDraw)
        self.canvas.mpl_connect("motion_notify_event", self._onHover)
        self.canvas.mpl_connect("axes_leave_event", self._onAxesLeave)

        self._updateFilterVisibility()
        self._updateDerivVisibility()

    def _detectSiblingAxes(self):
        """Find sibling vector components (e.g. _y, _z for _x) in self._numeric_keys."""
        m = re.match("^(.*_)([fctvw]?)([xyz])$", self.signal_key)
        if m is None:
            return []
        base, pfx, axis = m.group(1), m.group(2), m.group(3)
        siblings = []
        for ax in ("x", "y", "z"):
            if ax == axis:
                continue
            cand = "{}{}{}".format(base, pfx, ax)
            if cand in self.data:
                siblings.append(cand)
        return siblings

    def _filterSubtractCombo(self, text):
        q = text.strip().lower()
        cur = self.subSigCombo.currentText()
        self.subSigCombo.blockSignals(True)
        self.subSigCombo.clear()
        matches = [k for k in self._numeric_keys if q in k.lower()] if q else self._numeric_keys
        self.subSigCombo.addItems(matches)
        if cur in matches:
            self.subSigCombo.setCurrentText(cur)
        self.subSigCombo.blockSignals(False)
        self._updatePreview()

    def _onModeChanged(self, idx):
        self.paramStack.setCurrentIndex(idx)
        if idx == 1:  # Derivative
            self.separateAxisCheck.setChecked(True)
        elif idx in (0, 2, 3, 4):  # Filter, Norm, Subtract, Scale
            self.separateAxisCheck.setChecked(False)
        elif idx == 5:  # FFT Only
            self.showFftCheck.setChecked(True)
        self._updatePreview()

    def _updateFilterVisibility(self):
        ft = self.filterTypeCombo.currentText()
        is_butter = ft.startswith("Butterworth")
        is_band = ft == "Butterworth Band-pass"
        is_savgol = ft == "Savitzky-Golay"
        is_win = ft in ("Savitzky-Golay", "Moving Average", "Median Filter")
        is_ema = ft.startswith("Exponential")

        self.cutoffLabel.setText("Low cutoff:" if is_band else "Cutoff freq:")
        self.cutoffLabel.setVisible(is_butter)
        self.cutoffSpin.setVisible(is_butter)
        self.cutoffHighLabel.setVisible(is_band)
        self.cutoffHighSpin.setVisible(is_band)
        self.orderLabel.setVisible(is_butter)
        self.orderSpin.setVisible(is_butter)
        self.windowLabel.setVisible(is_win)
        self.windowSpin.setVisible(is_win)
        self.polyLabel.setVisible(is_savgol)
        self.polySpin.setVisible(is_savgol)
        self.alphaLabel.setVisible(is_ema)
        self.alphaSpin.setVisible(is_ema)

    def _updateDerivVisibility(self):
        m = self.derivMethodCombo.currentText()
        is_savgol = m == "Savitzky-Golay derivative"
        is_gauss = m == "Gaussian-smoothed derivative"
        self.derivWindowLabel.setVisible(is_savgol)
        self.derivWindowSpin.setVisible(is_savgol)
        self.derivPolyLabel.setVisible(is_savgol)
        self.derivPolySpin.setVisible(is_savgol)
        self.derivSigmaLabel.setVisible(is_gauss)
        self.derivSigmaSpin.setVisible(is_gauss)

    def _currentStepDescription(self):
        mode = self.modeCombo.currentIndex()
        if mode == 0:
            ft = self.filterTypeCombo.currentText()
            if ft == "Butterworth Low-pass":
                return "LPF({:.2g}Hz, n={})".format(self.cutoffSpin.value(), self.orderSpin.value())
            if ft == "Butterworth High-pass":
                return "HPF({:.2g}Hz, n={})".format(self.cutoffSpin.value(), self.orderSpin.value())
            if ft == "Butterworth Band-pass":
                return "BPF({:.2g}-{:.2g}Hz, n={})".format(
                    self.cutoffSpin.value(), self.cutoffHighSpin.value(), self.orderSpin.value()
                )
            if ft == "Savitzky-Golay":
                return "SavGol(w={}, p={})".format(self.windowSpin.value(), self.polySpin.value())
            if ft == "Moving Average":
                return "MA(w={})".format(self.windowSpin.value())
            if ft == "Median Filter":
                return "Median(w={})".format(self.windowSpin.value())
            return "EMA(a={:.3g})".format(self.alphaSpin.value())
        elif mode == 1:
            order = self.derivOrderCombo.currentIndex() + 1
            return "d{}y/dt{}({})".format(
                "" if order == 1 else "2",
                "" if order == 1 else "2",
                self.derivMethodCombo.currentText().split(" ")[0],
            )
        elif mode == 2:
            extras = [
                c.currentText()
                for c in (self.normSig2Combo, self.normSig3Combo)
                if c.currentText() != "(None)"
            ]
            return "Norm({})".format(1 + len(extras))
        elif mode == 3:
            return "Sub({})".format(self.subSigCombo.currentText())
        elif mode == 4:
            return "Scale({})".format(self.scaleEdit.text())
        return "Inspect"

    def _updatePreview(self):
        mode = self.modeCombo.currentIndex()
        try:
            if mode == 0:
                params = {
                    "cutoff": self.cutoffSpin.value(),
                    "cutoff_low": self.cutoffSpin.value(),
                    "cutoff_high": self.cutoffHighSpin.value(),
                    "order": self.orderSpin.value(),
                    "window": self.windowSpin.value(),
                    "polyorder": self.polySpin.value(),
                    "alpha": self.alphaSpin.value(),
                }
                self.preview_y = apply_filter(
                    self.working_y, self.dt, self.filterTypeCombo.currentText(), params
                )
                if self.preserveIntegralCheck.isChecked():
                    self.preview_y = match_integral(
                        self.working_y, self.preview_y, self.t
                    )
            elif mode == 1:
                order = self.derivOrderCombo.currentIndex() + 1
                params = {
                    "window": self.derivWindowSpin.value(),
                    "polyorder": self.derivPolySpin.value(),
                    "sigma": self.derivSigmaSpin.value(),
                }
                self.preview_y = apply_derivative(
                    self.working_y,
                    self.t,
                    self.dt,
                    order,
                    self.derivMethodCombo.currentText(),
                    params,
                )
            elif mode == 2:
                extras = []
                for combo in (self.normSig2Combo, self.normSig3Combo):
                    k = combo.currentText()
                    if k != "(None)" and k in self.data:
                        extras.append(self.data[k])
                self.preview_y = apply_norm(self.working_y, extras)
            elif mode == 3:
                other_key = self.subSigCombo.currentText()
                if other_key in self.data:
                    self.preview_y = apply_subtract(self.working_y, self.data[other_key])
                else:
                    self.preview_y = self.working_y.copy()
            elif mode == 4:
                try:
                    factor = float(self.scaleEdit.text())
                except ValueError:
                    factor = 1.0
                self.preview_y = apply_scale(self.working_y, factor)
            else:
                self.preview_y = self.working_y.copy()
            self.statusLabel.setText("")
        except Exception as e:
            self.statusLabel.setText("Error: {}".format(e))
            return
        self._redrawPlots()

    def _commitStep(self):
        if self.modeCombo.currentIndex() == 5:
            return
        self.working_y = self.preview_y.copy()
        self.history.append(self._currentStepDescription())
        self.historyLabel.setText("Pipeline: Original -> " + " -> ".join(self.history))
        self._updatePreview()

    def _resetSignal(self):
        self.working_y = self.original_y.copy()
        self.history = []
        self.historyLabel.setText("Pipeline: Original")
        self._updatePreview()

    def _redrawPlots(self):
        # Capture existing view limits before clearing so Lock X / Lock Y preserve zoom/pan
        prev_time_xlim = self._ax_time.get_xlim() if self._ax_time is not None else None
        prev_time_ylim = self._ax_time.get_ylim() if self._ax_time is not None else None
        prev_time2_ylim = (
            self._ax_time2.get_ylim() if self._ax_time2 is not None else None
        )
        prev_fft_xlim = self._ax_fft.get_xlim() if self._ax_fft is not None else None
        prev_fft_ylim = self._ax_fft.get_ylim() if self._ax_fft is not None else None

        self.fig.clear()
        self._ax_time = None
        self._ax_time2 = None
        self._ax_fft = None
        self._updating_fft = False
        self._hover_bg = None
        self._hover_marker = None
        self._hover_pick_radius = 8

        show_fft = self.showFftCheck.isChecked()
        if show_fft:
            ax_time = self.fig.add_subplot(211)
            ax_fft = self.fig.add_subplot(212)
        else:
            ax_time = self.fig.add_subplot(111)
            ax_fft = None
        self._ax_time = ax_time
        self._ax_fft = ax_fft

        # Time domain plot
        ax_time.plot(
            self.t,
            self.original_y,
            label="Original ({})".format(self.signal_key),
            color="#1f77b4",
            alpha=0.55,
            linewidth=1.0,
        )
        out_label = self.outputNameEdit.text().strip() or "Processed"
        if self.separateAxisCheck.isChecked():
            ax_time2 = ax_time.twinx()
            self._ax_time2 = ax_time2
            ax_time2.plot(
                self.t,
                self.preview_y,
                label=out_label,
                color="#d62728",
                linewidth=1.2,
            )
            ax_time2.set_ylabel(out_label, color="#d62728")
            ax_time.set_ylabel("Original", color="#1f77b4")
            h1, l1 = ax_time.get_legend_handles_labels()
            h2, l2 = ax_time2.get_legend_handles_labels()
            ax_time.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9)
        else:
            ax_time.plot(
                self.t,
                self.preview_y,
                label=out_label,
                color="#d62728",
                linewidth=1.2,
            )
            ax_time.set_ylabel("Value")
            ax_time.legend(loc="upper right", fontsize=9)
        ax_time.set_xlabel(self.x_key)
        ax_time.set_title("Time Domain: {}".format(self.signal_key))
        ax_time.grid(True, linestyle="--", alpha=0.5)

        if self.lockXCheck.isChecked() and prev_time_xlim is not None:
            ax_time.set_xlim(prev_time_xlim)
        if self.lockYCheck.isChecked() and prev_time_ylim is not None:
            ax_time.set_ylim(prev_time_ylim)
            if self._ax_time2 is not None and prev_time2_ylim is not None:
                self._ax_time2.set_ylim(prev_time2_ylim)

        ax_time.callbacks.connect("xlim_changed", self._onTimeXLimChanged)

        # FFT subplot
        if ax_fft is not None:
            self._populateFftAxis(
                ax_fft,
                time_xlim=ax_time.get_xlim(),
                prev_fft_xlim=prev_fft_xlim if self.lockXCheck.isChecked() else None,
                prev_fft_ylim=prev_fft_ylim if self.lockYCheck.isChecked() else None,
            )

        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _onTimeXLimChanged(self, ax):
        if (
            self._updating_fft
            or not self.fftZoomWindowCheck.isChecked()
            or self._ax_fft is None
        ):
            return
        self._updating_fft = True
        try:
            prev_fft_xlim = (
                self._ax_fft.get_xlim() if self.lockXCheck.isChecked() else None
            )
            prev_fft_ylim = (
                self._ax_fft.get_ylim() if self.lockYCheck.isChecked() else None
            )
            self._ax_fft.clear()
            self._populateFftAxis(
                self._ax_fft,
                time_xlim=ax.get_xlim(),
                prev_fft_xlim=prev_fft_xlim,
                prev_fft_ylim=prev_fft_ylim,
            )
            self.canvas.draw_idle()
        finally:
            self._updating_fft = False

    def _populateFftAxis(self, ax_fft, time_xlim, prev_fft_xlim=None, prev_fft_ylim=None):
        win = self.fftWindowCombo.currentText()
        scale = self.fftScaleCombo.currentText()
        rem_dc = self.fftRemoveDcCheck.isChecked()

        y_orig_in = self.original_y
        y_proc_in = self.preview_y
        title = "FFT Spectrum"

        if self.fftZoomWindowCheck.isChecked() and time_xlim is not None:
            x0, x1 = min(time_xlim[0], time_xlim[1]), max(time_xlim[0], time_xlim[1])
            mask = np.isfinite(self.t) & (self.t >= x0) & (self.t <= x1)
            if np.sum(mask) >= 2:
                y_orig_in = self.original_y[mask]
                y_proc_in = self.preview_y[mask]
                title = "FFT Spectrum ({} ∈ [{:.4g}, {:.4g}], N={})".format(
                    self.x_key, x0, x1, int(np.sum(mask))
                )

        f_orig, s_orig = compute_fft(y_orig_in, self.dt, win, rem_dc, scale)
        f_proc, s_proc = compute_fft(y_proc_in, self.dt, win, rem_dc, scale)
        ax_fft.plot(
            f_orig,
            s_orig,
            label="Original FFT",
            color="#1f77b4",
            alpha=0.55,
            linewidth=1.0,
        )
        ax_fft.plot(
            f_proc,
            s_proc,
            label="Processed FFT",
            color="#d62728",
            linewidth=1.2,
        )
        if self.fftLogYCheck.isChecked() and scale != "Power (dB)":
            ax_fft.set_yscale("log")
        ax_fft.set_xlabel("Frequency [Hz]")
        ax_fft.set_ylabel(scale)
        ax_fft.set_title(title)
        ax_fft.legend(loc="upper right", fontsize=9)
        ax_fft.grid(True, linestyle="--", alpha=0.5)

        if prev_fft_xlim is not None:
            ax_fft.set_xlim(prev_fft_xlim)
        if prev_fft_ylim is not None:
            ax_fft.set_ylim(prev_fft_ylim)

    def _onDraw(self, event):
        self._hover_bg = self.canvas.copy_from_bbox(self.fig.bbox)

    def _onAxesLeave(self, event):
        self._hover_tooltip.hide()
        self._clearHoverMarker()

    def _updateHoverMarker(self, ax, x, y, color):
        marker = self._hover_marker
        if marker is not None and marker.axes is ax and marker in ax.lines:
            marker.set_data([x], [y])
            marker.set_color(color)
            marker.set_visible(True)
        else:
            self._clearHoverMarker()
            (marker,) = ax.plot(
                [x],
                [y],
                marker="o",
                markersize=7,
                color=color,
                markeredgecolor="white",
                markeredgewidth=1.5,
                linestyle="None",
                zorder=10,
                animated=True,
            )
            self._hover_marker = marker
        if self._hover_bg is not None:
            self.canvas.restore_region(self._hover_bg)
            ax.draw_artist(marker)
            self.canvas.blit(self.fig.bbox)
        else:
            self.canvas.draw_idle()

    def _clearHoverMarker(self):
        marker = self._hover_marker
        if marker is not None:
            if self._hover_bg is not None and marker.get_visible():
                marker.set_visible(False)
                self.canvas.restore_region(self._hover_bg)
                self.canvas.blit(self.fig.bbox)
            elif marker.axes is not None:
                try:
                    marker.remove()
                except Exception:
                    pass
                self._hover_marker = None
                self.canvas.draw_idle()

    def _onHover(self, event):
        if event.inaxes is None:
            self._hover_tooltip.hide()
            self._clearHoverMarker()
            return

        axes = [
            ax
            for ax in (self._ax_time, self._ax_time2, self._ax_fft)
            if ax is not None
        ]
        if not axes:
            self._hover_tooltip.hide()
            self._clearHoverMarker()
            return

        best_dist = self._hover_pick_radius
        best = None  # (ax, label, x, y, color)
        mx, my = event.x, event.y
        p = np.array([mx, my], dtype=float)
        max_pts = 4000

        for ax in axes:
            x0, x1 = ax.get_xlim()
            if x0 > x1:
                x0, x1 = x1, x0
            vx0 = x0 - (x1 - x0) * 0.05
            vx1 = x1 + (x1 - x0) * 0.05
            for line in ax.lines:
                if line is self._hover_marker or not line.get_visible():
                    continue
                label = line.get_label()
                if not label or label.startswith("_"):
                    continue
                try:
                    xdata = np.asarray(line.get_xdata(orig=True), dtype=float)
                    ydata = np.asarray(line.get_ydata(orig=True), dtype=float)
                except Exception:
                    continue
                n = min(len(xdata), len(ydata))
                if n == 0:
                    continue
                xdata, ydata = xdata[:n], ydata[:n]
                vis_idx = np.flatnonzero((xdata >= vx0) & (xdata <= vx1))
                if len(vis_idx) == 0:
                    continue
                if len(vis_idx) > max_pts:
                    vis_idx = vis_idx[:: max(1, len(vis_idx) // max_pts)]
                xv, yv = xdata[vis_idx], ydata[vis_idx]
                valid = np.isfinite(xv) & np.isfinite(yv)
                if not np.any(valid):
                    continue
                try:
                    xy_pixels = ax.transData.transform(np.column_stack((xv, yv)))
                except Exception:
                    continue
                seg_indices = np.where(valid[:-1] & valid[1:])[0]
                if len(seg_indices) > 0:
                    p1_pix = xy_pixels[seg_indices]
                    p2_pix = xy_pixels[seg_indices + 1]
                    d = p2_pix - p1_pix
                    seg_len_sq = np.sum(d**2, axis=1)
                    t = np.clip(
                        np.sum((p - p1_pix) * d, axis=1)
                        / np.where(seg_len_sq < 1e-12, 1.0, seg_len_sq),
                        0.0,
                        1.0,
                    )
                    proj = p1_pix + t[:, None] * d
                    dists = np.hypot(p[0] - proj[:, 0], p[1] - proj[:, 1])
                    min_idx = int(np.nanargmin(dists))
                    min_dist = dists[min_idx]
                    local_idx = (
                        seg_indices[min_idx]
                        if t[min_idx] < 0.5
                        else seg_indices[min_idx] + 1
                    )
                else:
                    valid_idx = np.where(valid)[0]
                    dists = np.hypot(
                        p[0] - xy_pixels[valid_idx, 0], p[1] - xy_pixels[valid_idx, 1]
                    )
                    min_idx = int(np.nanargmin(dists))
                    min_dist = dists[min_idx]
                    local_idx = valid_idx[min_idx]

                if min_dist < best_dist:
                    best_dist = min_dist
                    best = (
                        ax,
                        label,
                        float(xv[local_idx]),
                        float(yv[local_idx]),
                        line.get_color(),
                    )

        if best is None:
            self._hover_tooltip.hide()
            self._clearHoverMarker()
            return

        ax_b, label_b, bx, by, color_b = best
        self._updateHoverMarker(ax_b, bx, by, color_b)
        x_lbl = "f" if ax_b is self._ax_fft else self.x_key
        unit = " Hz" if ax_b is self._ax_fft else ""
        self._hover_tooltip.setText(
            "<b>{}</b><br/>{}: {:.5g}{}<br/>y: {:.5g}".format(
                label_b, x_lbl, bx, unit, by
            )
        )
        self._hover_tooltip.setTextFormat(QtCore.Qt.RichText)
        self._hover_tooltip.adjustSize()

        cw, ch = self.canvas.width(), self.canvas.height()
        tw, th = self._hover_tooltip.width(), self._hover_tooltip.height()
        wx = int(event.x) + 12
        wy = ch - int(event.y) - th - 8
        if wx + tw > cw:
            wx = int(event.x) - tw - 12
        if wy < 0:
            wy = ch - int(event.y) + 8
        self._hover_tooltip.move(wx, wy)
        self._hover_tooltip.show()
        self._hover_tooltip.raise_()

    def _saveSignal(self):
        out_name = self.outputNameEdit.text().strip()
        if not out_name:
            out_name = self._defaultOutputName()
            self.outputNameEdit.setText(out_name)
        self.data[out_name] = self.preview_y.copy()
        if self.plotOnSourceCheck.isChecked() and self.source_tab is not None:
            try:
                if self.side == 0:
                    self.source_tab.ui.canvas.add_plot_left(
                        self.source_tab.x_data, out_name, out_name
                    )
                    if out_name not in self.source_tab.y1Selected:
                        self.source_tab.y1Selected.append(out_name)
                else:
                    self.source_tab.ui.canvas.add_plot_right(
                        self.source_tab.x_data, out_name, out_name
                    )
                    if out_name not in self.source_tab.y2Selected:
                        self.source_tab.y2Selected.append(out_name)
                self.source_tab.ui.canvas._cached_bounds_key = None
                self.source_tab.ui.canvas.draw()
            except Exception:
                pass
        self.data.notify_update()
        self.statusLabel.setText("Saved '{}' to log!".format(out_name))
        self.outputNameEdit.setText(self._defaultOutputName())
