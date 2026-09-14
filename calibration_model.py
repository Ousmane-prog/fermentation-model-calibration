"""
Calibration model for fermentation dynamics.

This module encapsulates the model equations, simulation, and optimization logic
to enable parallel bootstrap calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
import scipy.integrate as scint
from scipy.optimize import minimize
import pickle


@dataclass
class CalibrationConfig:
    """Configuration for calibration."""
    path_data: str
    param_file: str
    method_name: str = "Nelder-Mead"
    random_seed: int = 42
    param0: tuple = None
    xatol: float = 1e-4
    maxiter: int = 5000
    maxfev: int = 5000


# Global state (initialized once)
_config: CalibrationConfig = None
_param_ini: list = []
_param_ini_val: list = []
_paramval: dict = {}
_no_calib: list = []
_no_calib_to_idx: dict = {}  # Mapping from experiment number to array index
_infoset: np.ndarray = None
_tempref: float = 23
_S0_init: float = 200
_nbcurve: int = 0

# Data arrays
_datatime: list = []
_datatimepop: list = []
_s0: list = []
_tf: list = []
_tadd: list = []
_temp: list = []
_n0: list = []
_datatime_iaa: list = []
_data_iaa: list = []
_datatime_iaa_aug: list = []
_data_iaa_aug: list = []
_datatime_n: list = []
_data_n: list = []
_datatemperature: list = []

# Parameters to identify
_param_aidentif: list = ["transition", "coeff_hIAA", "coeff_kIAA"]
_nbcoeff_transi: int = 1
_nbcoeff_hiaa: int = 1
_nbcoeff_kiaa: int = 3

# Weights for cost function
_poids_integral: float = 1
_poids_final: float = 0


def FunctionSomme(S, coeff_kS, forme):
    """Apply various functional forms to concentration-dependent parameters."""
    o = 0
    if forme == "poly":
        for k in range(np.size(coeff_kS)):
            o += (S**k) * coeff_kS[k]
    elif forme == "Hill":
        o = coeff_kS[0] * S**coeff_kS[2] / (coeff_kS[1]**coeff_kS[2] + S**coeff_kS[2])
    elif forme == "Michaelis-menten":
        o = S / (coeff_kS[0] + S)
    elif forme == "anti Michaelis-menten":
        o = coeff_kS[0] / (coeff_kS[0] + S)
    elif forme == "bosse":
        z = (S - coeff_kS[1]) / coeff_kS[2]
        o = coeff_kS[0] / (1 + z**2)
    elif forme == "exp":
        o = coeff_kS[0] * np.exp(-coeff_kS[1] * S)
    elif forme == "saturation":
        o = coeff_kS[0]**coeff_kS[1] / (coeff_kS[0]**coeff_kS[1] + S**coeff_kS[1])
    elif forme == "anti-Hill":
        o = coeff_kS[0] * coeff_kS[1]**coeff_kS[2] / (coeff_kS[1]**coeff_kS[2] + S**coeff_kS[2])
    elif forme == "bosse exp":
        o = coeff_kS[0] * S * np.exp(-S / coeff_kS[1])
    elif forme == "Hill3":
        o = coeff_kS[0] * S**3 / (0.2**3 + S**3)
    return o


def FunctionTemp(T, tempref, coeff_kT, forme):
    """Apply temperature-dependent functions."""
    o = 0
    if forme == "poly":
        o += 1
        for k in range(np.size(coeff_kT)):
            o += ((T - tempref)**(k + 1)) * coeff_kT[k]
    elif forme == "bosse exp":
        o = T / tempref * np.exp(-(T - tempref) * coeff_kT[0])
    elif forme == "Arrhenius":
        o = np.exp(-coeff_kT[0] * ((1 / T) - (1 / tempref)))
    elif forme == "Sharpe-Schoolfield":
        s = 1 + np.exp(-coeff_kT[1] * (1 / tempref - 1 / coeff_kT[2]))
        o = (
            s
            * np.exp(-coeff_kT[0] * (1 / T - 1 / tempref))
            / (1 + np.exp(-coeff_kT[1] * (1 / T - 1 / coeff_kT[2])))
        )
    return o


def fermenter(x, t, S0, paramval1, tf, tadd, Naj, Tempval, Datat, Datay):
    """Model equations (ODE system) for fermentation dynamics."""
    N = x[0]  # Nitrogen
    B = x[1]  # Biomass
    Ntr = x[2]  # Ntr
    CO2 = x[3]  # CO2
    D = x[4]  # ACoA
    Enz = x[5]  # Enzyme
    IAA = x[6]  # IAA

    if Tempval == 0:  # anisothermal
        Tval = np.interp(t, Datat, Datay)
    else:  # isothermal
        Tval = Tempval

    S = max(S0 - 2.17 * CO2, 0)  # conversion CO2 to sugar
    if D < 0:
        D = 0

    # CCM Temperature functions
    kB = (
        paramval1["coeffb_kB"]
        * (Tval - paramval1["coeffTmin_kB"])
        * (1 - np.exp(paramval1["coeffc_kB"] * (Tval - paramval1["coeffTmax_kB"])))
    ) ** 2
    kTN = (
        paramval1["coeff1_kTN"]
        + paramval1["coeff2_kTN"] * Tval
        + paramval1["coeff3_kTN"] * Tval**2
    )
    kNtr = paramval1["coeff1_kNtr"] + paramval1["coeff2_kNtr"] * Tval
    kCO2 = paramval1["coeff1_kCO2"] + paramval1["coeff2_kCO2"] * Tval

    # expression of f(S), the fraction of nitrogen used for growth
    coeffhB = paramval1["coeff_hB"]
    hB = coeffhB[0] * S / (coeffhB[1] + S)

    coeffhNtr = paramval1["coeff_hNtr"]
    hNtr = np.exp(-coeffhNtr * S)

    coeffnus = paramval1["coeff_nuS"]
    nuS = coeffnus[0] * S / (S + coeffnus[1] + coeffnus[2] * S * (CO2**coeffnus[3]))

    # nitrogen consumption rate
    MuN = (paramval1["Kn0"] * N) / (
        N + paramval1["Kn"] + paramval1["KNI"] * N * abs(CO2) ** paramval1["alphaN"]
    )

    # temperature dependent functions
    kIAA = FunctionTemp(Tval, _tempref, paramval1["coeff_kIAA"], "Sharpe-Schoolfield")

    # Enzyme and aroma kinetics
    transi = FunctionSomme(S, paramval1["transition"], "anti Michaelis-menten")
    MM = Enz * FunctionSomme(D, paramval1["coeff_hIAA"], "Hill3")

    # initialization of the derivative vector
    dx = np.zeros(7)

    # Equation of the nitrogen concentration
    dx0 = -kTN * B * MuN

    # Equation of the biomass concentration
    dx1 = -dx0 * hB * kB

    # Equation of Ntr
    dx2 = -dx0 * hNtr * kNtr

    # Equation of CO2
    dx3 = kCO2 * nuS * Ntr

    # ACoA equation
    dx4 = transi * dx3 - MM * kIAA - D

    # Equation of the enzyme concentration
    dx5 = (-dx0) * transi

    # Equation of the IAA concentration
    dx6 = MM * kIAA

    dx[0] = dx0
    dx[1] = dx1
    dx[2] = dx2
    dx[3] = dx3
    dx[4] = dx4
    dx[5] = dx5
    dx[6] = dx6

    return dx


def fonctiong(i, y, t, Data_t, Data):
    """Distance between simulated (y) and real (Data) at point t_i."""
    f = np.interp(Data_t[i], t, y)
    return (Data[i] - f) ** 2


def fonctionh(y, t, tf, Data_t, Data):
    """Cost function for minimization."""
    Somme = 0
    Somme_den = 0
    for i in range(len(Data) - 1):
        if Data_t[i + 1] <= tf:
            Delta = Data_t[i + 1] - Data_t[i]
            Trapeze = Delta * 0.5 * (
                fonctiong(i + 1, y, t, Data_t, Data) + fonctiong(i, y, t, Data_t, Data)
            )
            Somme += Trapeze
            Trapeze = Delta * 0.5 * ((Data[i + 1]) ** 2 + (Data[i]) ** 2)
            Somme_den += Trapeze
    if tf == 0:
        res = 0
    else:
        res = (Somme / Somme_den) * (1 / tf)
    return res


def simul(param_opt, selected_exps=None):
    """
    Simulate the model with given parameters.
    
    Args:
        param_opt: Optimized parameters
        selected_exps: List of experiment indices to use (for bootstrap sampling)
    
    Returns:
        Tuple of (simut, simuy, paramval1)
    """
    if selected_exps is None:
        selected_exps = range(_nbcurve)

    # initialization of the parameters
    paramval1 = {}
    for k in range(len(_param_ini)):
        paramval1[_param_ini[k]] = _param_ini_val[k]

    # loop on the optimized parameters values
    nn = 0
    for k in range(len(_param_aidentif)):
        if _param_aidentif[k] == "coeff_kIAA":
            paramval1[_param_aidentif[k]] = np.hstack(
                [param_opt[nn : nn + _nbcoeff_kiaa]]
            )
            nn += _nbcoeff_kiaa
        elif _param_aidentif[k] == "transition":
            paramval1[_param_aidentif[k]] = np.hstack(
                [param_opt[nn : nn + _nbcoeff_transi]]
            )
            nn += _nbcoeff_transi
        elif _param_aidentif[k] == "coeff_hIAA":
            paramval1[_param_aidentif[k]] = np.hstack(
                [param_opt[nn : nn + _nbcoeff_hiaa]]
            )
            nn += _nbcoeff_hiaa

    # simulation of the model
    simut = []
    simuy = []

    for idx in selected_exps:
        # Map experiment number to array index
        k = _no_calib_to_idx[idx]
        sucre0 = _s0[k]
        x0 = np.array([_n0[k], 1e9, 0, 0, 0, 0, 0])

        if (_tadd[k] < _tf[k]) and (_tadd[k] > 0):  # nitrogen addition
            # Simulation 1: before nitrogen addition
            t1 = np.arange(0, _tadd[k], 0.01)
            y1 = scint.odeint(
                fermenter,
                x0,
                t1,
                args=(
                    sucre0,
                    paramval1,
                    _tf[k],
                    _tadd[k],
                    0,
                    _temp[k],
                    _datatime[k],
                    _datatemperature[k],
                ),
            )

            # Simulation 2: after nitrogen addition
            x0 = np.copy(y1[-1, :])
            x0[0] = x0[0] + 0  # Nadd value

            t2 = np.arange(_tadd[k], _tf[k] + 105, 0.01)
            y2 = scint.odeint(
                fermenter,
                x0,
                t2,
                args=(
                    sucre0,
                    paramval1,
                    _tf[k],
                    _tadd[k],
                    0,
                    _temp[k],
                    _datatime[k],
                    _datatemperature[k],
                ),
            )

            # concatenation
            t = np.hstack([t1, t2])
            y = np.vstack([y1, y2])
        else:  # no nitrogen addition
            t = np.arange(0, _tf[k] + 105, 0.01)
            y = scint.odeint(
                fermenter,
                x0,
                t,
                args=(
                    sucre0,
                    paramval1,
                    _tf[k],
                    _tadd[k],
                    0,
                    _temp[k],
                    _datatime[k],
                    _datatemperature[k],
                ),
            )

        simut.append(t)
        simuy.append(y)

    return simut, simuy, paramval1


def cmin(param, selected_exps=None):
    """Cost function to minimize."""
    if selected_exps is None:
        selected_exps = range(_nbcurve)

    simut, simuy, paramval1 = simul(param, selected_exps)

    # Computation of the value of the cost-function
    c = 0

    exp_idx = 0
    for orig_idx in selected_exps:
        k = _no_calib_to_idx[orig_idx]  # Map experiment number to array index
        tt = simut[exp_idx]
        vv = simuy[exp_idx][:, -1]

        # Assuming type_aromes[k] == 1 (continuous measurement)
        c += fonctionh(vv, tt, _tf[k], _datatime_iaa[k], _data_iaa[k]) * _poids_integral
        c += (
            fonctiong(-1, vv, tt, _datatime_iaa_aug[k], _data_iaa_aug[k])
            * _poids_final
        )

        exp_idx += 1

    return c


def initialize(config: CalibrationConfig):
    """
    Initialize the calibration model with configuration and data.
    
    Args:
        config: CalibrationConfig object with paths and settings
    """
    global _config, _param_ini, _param_ini_val, _paramval, _no_calib, _infoset
    global _datatime, _s0, _tf, _tadd, _temp, _n0, _datatime_iaa, _data_iaa
    global _datatime_iaa_aug, _data_iaa_aug, _nbcurve, _datatemperature

    _config = config

    # Load model parameters from pickle file
    with open(config.param_file, "rb") as f:
        paramval_step5 = pickle.load(f)

    _paramval["B0"] = paramval_step5["B0"] * 1e9

    # hB
    _paramval["coeff_hB"] = paramval_step5["coeff_kS"].copy()
    _paramval["coeff_hB"][0] = _paramval["coeff_hB"][0] * 1e11

    kB24 = (
        paramval_step5["coeffb_kB"]
        * (24 - paramval_step5["coeffTmin_kB"])
        * (1 - np.exp(paramval_step5["coeffc_kB"] * (24 - paramval_step5["coeffTmax_kB"])))
    ) ** 2
    if 24 < paramval_step5["coeffTmin_kB"]:
        kB24 = 0
    if 24 > paramval_step5["coeffTmax_kB"]:
        kB24 = 0
    _paramval["coeff_hB"][0] = _paramval["coeff_hB"][0] * kB24

    # kB
    _paramval["coeffb_kB"] = paramval_step5["coeffb_kB"]
    _paramval["coeffTmin_kB"] = paramval_step5["coeffTmin_kB"]
    _paramval["coeffc_kB"] = paramval_step5["coeffc_kB"]
    _paramval["coeffTmax_kB"] = paramval_step5["coeffTmax_kB"]
    _paramval["coeffb_kB"] = _paramval["coeffb_kB"] / np.sqrt(kB24)

    # hNtr
    _paramval["coeff_hNtr"] = paramval_step5["coeff_kS"][1]

    # MuN
    _paramval["Kn"] = paramval_step5["Kn"]
    _paramval["KNI"] = paramval_step5["KNI"]
    _paramval["alphaN"] = paramval_step5["alphaN"]
    _paramval["Kn0"] = paramval_step5["k3"] * 1e-12

    kN24 = (
        paramval_step5["coeff1_kTN"]
        + paramval_step5["coeff2_kTN"] * 24
        + paramval_step5["coeff3_kTN"] * 24**2
    )
    _paramval["Kn0"] = _paramval["Kn0"] * kN24

    # kN
    _paramval["coeff1_kTN"] = paramval_step5["coeff1_kTN"] / kN24
    _paramval["coeff2_kTN"] = paramval_step5["coeff2_kTN"] / kN24
    _paramval["coeff3_kTN"] = paramval_step5["coeff3_kTN"] / kN24

    # kCO2
    kCO2func24 = paramval_step5["coeff1_kCO2"] + paramval_step5["coeff2_kCO2"] * 24
    _paramval["coeff1_kCO2"] = paramval_step5["coeff1_kCO2"] / kCO2func24
    _paramval["coeff2_kCO2"] = paramval_step5["coeff2_kCO2"] / kCO2func24

    # kNtr
    kNtrfunc24 = (
        paramval_step5["coeff1_kNtr"] + paramval_step5["coeff2_kNtr"] * 24
    )
    _paramval["coeff1_kNtr"] = paramval_step5["coeff1_kNtr"] / kNtrfunc24
    _paramval["coeff2_kNtr"] = paramval_step5["coeff2_kNtr"] / kNtrfunc24

    # nuS
    _paramval["coeff_nuS"] = paramval_step5["coeff_nuS"].copy()
    _paramval["coeff_nuS"][0] = (
        _paramval["coeff_nuS"][0]
        * paramval_step5["coeff_kS"][0]
        * 1e11
        * kNtrfunc24
        * kCO2func24
    )

    # hP
    _paramval["transition"] = 0
    _paramval["coeff_hIAA"] = 0
    _paramval["eta"] = 1
    _paramval["V"] = 1
    _paramval["coeff_kIAA"] = [0]

    # Setup parameter lists
    param_names = [
        "B0", "coeff_hB", "coeffb_kB", "coeffTmin_kB", "coeffc_kB",
        "coeffTmax_kB", "coeff_hNtr", "Kn", "KNI", "alphaN", "Kn0",
        "coeff1_kTN", "coeff2_kTN", "coeff3_kTN", "coeff1_kCO2",
        "coeff2_kCO2", "coeff1_kNtr", "coeff2_kNtr", "coeff_nuS",
        "coeff_hIAA", "transition", "eta", "V", "coeff_kIAA", "eta"
    ]
    _param_ini.clear()
    _param_ini_val.clear()
    for name in param_names:
        _param_ini.append(name)
        _param_ini_val.append(_paramval[name])

    # Load dataset info
    infoset_data = np.loadtxt(f"{config.path_data}/Info_dataset.txt")
    _infoset = infoset_data
    
    # Set calibration experiments
    _no_calib.clear()
    _no_calib.extend([1, 2, 3, 4, 6, 7, 9, 10, 11])

    # Load data from data.py-like initialization
    _load_calibration_data(config.path_data)


def _load_calibration_data(path_data):
    """Load all experimental data from files."""
    global _datatime, _s0, _tf, _tadd, _temp, _n0, _datatime_iaa, _data_iaa
    global _datatime_iaa_aug, _data_iaa_aug, _nbcurve, _datatemperature, _no_calib, _no_calib_to_idx

    if not _no_calib:
        _no_calib.clear()
        _no_calib.extend([1, 2, 3, 4, 6, 7, 9, 10, 11])

    # Create mapping from experiment number to array index
    _no_calib_to_idx.clear()
    for idx, exp_num in enumerate(_no_calib):
        _no_calib_to_idx[exp_num] = idx

    _datatime.clear()
    _s0.clear()
    _tf.clear()
    _tadd.clear()
    _temp.clear()
    _n0.clear()
    _datatime_iaa.clear()
    _data_iaa.clear()
    _datatime_iaa_aug.clear()
    _data_iaa_aug.clear()
    _datatemperature.clear()

    # Load info dataset
    infoset = np.loadtxt(f"{path_data}/Info_dataset.txt")
    ind0 = infoset[:, 0].astype(int).tolist()

    # Map experiment numbers to indices
    ind = []
    for k in range(len(_no_calib)):
        indi = ind0.index(_no_calib[k])
        ind.append(indi)

    # Get experiment info
    _n0.extend(infoset[ind, 1] / 1000)
    _tadd.extend(infoset[ind, 2])
    _temp.extend(infoset[ind, 4])

    # Load experiment data files
    for k in range(len(_no_calib)):
        exp_num = _no_calib[k]

        # CO2 data
        co2_data = np.loadtxt(f"{path_data}/CO2_{exp_num}.txt")
        _datatime.append(co2_data[:, 0])
        _datatemperature.append(co2_data[:, 3] if co2_data.shape[1] > 3 else None)

        # Estimate initial sugar
        co2_conc = np.maximum(co2_data[:, 1], 0)
        s0_temp = 2.17 * max(co2_conc)
        vcco2_final = co2_data[-1, 2] if co2_data.shape[1] > 2 else 0
        if vcco2_final > 0.04:
            s0_temp = _S0_init
        _s0.append(s0_temp)
        _tf.append(_datatime[-1][-1])

        # IAA data (if exists)
        try:
            iaa_data = np.loadtxt(f"{path_data}/Aromes_{exp_num}.txt")
            _datatime_iaa.append(iaa_data[:, 0])
            _data_iaa.append(iaa_data[:, 1])
            # For augmented data, assume same as regular for now
            _datatime_iaa_aug.append(iaa_data[:, 0])
            _data_iaa_aug.append(iaa_data[:, 1])
        except:
            _datatime_iaa.append(np.array([]))
            _data_iaa.append(np.array([]))
            _datatime_iaa_aug.append(np.array([]))
            _data_iaa_aug.append(np.array([]))

    _nbcurve = len(_no_calib)


def calibrate(sample_indices, param0=None, bootstrap_mode=False):
    """
    Calibrate the model on a given sample of experiments.
    
    Args:
        sample_indices: List of experiment indices to use
        param0: Initial parameter values (tuple)
        bootstrap_mode: If True, suppress some output
    
    Returns:
        Optimization result object
    """
    if param0 is None:
        param0 = _config.param0 if _config else [50, 0.45, 50, 150, 30]

    # Optimize
    result = minimize(
        lambda p: cmin(p, sample_indices),
        param0,
        bounds=[(0, 400), (0, 5), (0, 400), (0, 400), (18, 50)],
        method=_config.method_name if _config else "Nelder-Mead",
        options={"xatol": _config.xatol if _config else 1e-4,
                 "maxiter": _config.maxiter if _config else 5000,
                 "maxfev": _config.maxfev if _config else 5000},
    )

    if not bootstrap_mode:
        print(f"Optimization result: {result}")

    return result


def get_paramval():
    """Get the current parameter values dictionary."""
    return _paramval.copy()
