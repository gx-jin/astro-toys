from uncertainties import unumpy
import numpy as np
from typing import Tuple, Union, Optional
import logging

###############################################################################
# Constants

c = 2.99792458e5  # speed of light, km/s

# AGN correction constants from Ji et al. (2019)
AGN_CORR_N2_COEFF = 0.63
AGN_CORR_S2_COEFF = 0.51
AGN_CORR_O3_COEFF = 0.59
AGN_CORR_P1_C2 = 0.14
AGN_CORR_P1_C1 = 0.96
AGN_CORR_P1_C0 = 0.47

# Balmer decrement and attenuation constants
INTRINSIC_HA_HB_RATIO = 2.86  # Theoretical intrinsic Hα/Hβ ratio
DOMINGUEZ_EXPONENT = 2.62404  # Dominguez et al. (2013) ApJ Eq.6
DOMINGUEZ_ERROR = 0.6304
AV_MAX = 10**1.3  # Maximum Av value (clip at ~20 mag)

# Emission line wavelengths (Angstroms)
WAVE_HBETA = 4861.0
WAVE_HALPHA = 6563.0

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

################################################################################


def ha_agncorr_lines(lines: np.ndarray, error: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Correct Hα flux for AGN contamination and dust attenuation.
    
    This function applies AGN correction using the method from Ji et al. (2019)
    and dust correction using Dominguez et al. (2013) Balmer decrement method.
    
    Args:
        lines: Array of emission line fluxes in order: [Hβ, [OIII], Hα, [NII], [SII]6716, [SII]6731]
        error: Array of 1-sigma errors corresponding to lines (same order)
        
    Returns:
        tuple: (corrected_ha_flux, corrected_ha_error, star_formation_fraction)
            - corrected_ha_flux: Hα flux corrected for AGN and dust
            - corrected_ha_error: 1-sigma error of corrected flux
            - star_formation_fraction: Fraction of Hα from star formation (0-1)
            
    Raises:
        ValueError: If lines or error arrays don't have exactly 6 elements
        
    References:
        - Ji et al. (2019) for AGN correction
        - Dominguez et al. (2013) ApJ Eq.6 for dust correction
    """
    if not (len(lines) == 6 and len(error) == 6):
        raise ValueError("'lines' and 'error' must both have exactly 6 elements")
    
    # Create uncertainty arrays for each emission line
    flux_hbeta = unumpy.uarray(lines[0], error[0])
    flux_oiii = unumpy.uarray(lines[1], error[1])
    flux_halpha = unumpy.uarray(lines[2], error[2])
    flux_nii = unumpy.uarray(lines[3], error[3])
    flux_sii = unumpy.uarray(lines[4], error[4]) + unumpy.uarray(lines[5], error[5])
    
    # Calculate line ratios (log scale)
    log_oiii_hbeta = np.log10(unumpy.nominal_values(flux_oiii / flux_hbeta))
    log_nii_halpha = np.log10(unumpy.nominal_values(flux_nii / flux_halpha))
    log_sii_halpha = np.log10(unumpy.nominal_values(flux_sii / flux_halpha))
    
    # AGN correction: calculate PCA component from Ji et al. (2019)
    p1 = (AGN_CORR_N2_COEFF * log_nii_halpha + 
          AGN_CORR_S2_COEFF * log_sii_halpha + 
          AGN_CORR_O3_COEFF * log_oiii_hbeta)
    
    # Calculate star formation fraction (clip between 0.1 and 1.0)
    fsfr = 1.0 - np.clip(AGN_CORR_P1_C2 * p1**2 + AGN_CORR_P1_C1 * p1 + AGN_CORR_P1_C0, 0.0, 0.9)
    
    # Dust correction using Balmer decrement (Dominguez et al. 2013)
    correction_factor_unlim = (flux_halpha / flux_hbeta / INTRINSIC_HA_HB_RATIO) ** unumpy.uarray(
        DOMINGUEZ_EXPONENT, DOMINGUEZ_ERROR
    )
    
    # Clip correction factor to reasonable range (Av: 0-3 mag)
    correction_val = np.clip(unumpy.nominal_values(correction_factor_unlim), 1.0, AV_MAX)
    correction_factor = unumpy.uarray(correction_val, unumpy.std_devs(correction_factor_unlim))
    
    # Apply corrections
    flux_halpha_corrected = flux_halpha * correction_factor
    
    return (unumpy.nominal_values(flux_halpha_corrected) * fsfr, 
            unumpy.std_devs(flux_halpha_corrected), 
            fsfr)


def _extinction_ccm89(wave: Union[float, np.ndarray], R_V: float = 3.1) -> Union[float, np.ndarray]:
    """
    Cardelli, Clayton, & Mathis (1989) extinction law.

    This function calculates the extinction curve k(lambda) = A(lambda) / E(B-V).
    The wavelength must be in Angstroms.

    Args:
        wave (np.ndarray or float): Wavelength(s) in Angstroms.
        R_V (float): Total-to-selective extinction ratio. Default is 3.1.

    Returns:
        np.ndarray or float: The extinction curve value k(lambda).
    """
    x = 10000.0 / np.asarray(wave)  # Convert to inverse microns (1/μm)
    k = np.zeros_like(x)

    # Infrared region (0.3 <= x < 1.1 μm⁻¹, wavelength > 9091 Å)
    ir_mask = (x >= 0.3) & (x < 1.1)
    if np.any(ir_mask):
        y = x[ir_mask]
        a = 0.574 * (y ** 1.61)
        b = -0.527 * (y ** 1.61)
        k[ir_mask] = a + b / R_V

    # Optical/NIR region (1.1 <= x < 3.3 μm⁻¹, 3030-9091 Å)
    opt_mask = (x >= 1.1) & (x < 3.3)
    if np.any(opt_mask):
        y = x[opt_mask] - 1.82
        a = (1 + 0.17699*y - 0.50447*y**2 - 0.02427*y**3 + 
             0.72085*y**4 + 0.01979*y**5 - 0.77530*y**6 + 0.32999*y**7)
        b = (1.41338*y + 2.28305*y**2 + 1.07233*y**3 - 5.38434*y**4 - 
             0.62251*y**5 + 5.30260*y**6 - 2.09002*y**7)
        k[opt_mask] = a + b / R_V

    # UV region (3.3 <= x < 8.0 μm⁻¹, 1250-3030 Å)
    uv_mask = (x >= 3.3) & (x < 8.0)
    if np.any(uv_mask):
        y = x[uv_mask]
        # Far-UV bump correction factors
        Fa = -0.04473 * (y - 5.9)**2 - 0.009779 * (y - 5.9)**3
        Fb = 0.2130 * (y - 5.9)**2 + 0.1207 * (y - 5.9)**3
        a = 1.752 - 0.316*y - 0.104/((y - 4.67)**2 + 0.341) + Fa
        b = -3.090 + 1.825*y + 1.206/((y - 4.62)**2 + 0.263) + Fb
        k[uv_mask] = a + b / R_V
        
    # Far-UV region (8.0 <= x <= 10.0 μm⁻¹, 1000-1250 Å)
    fuv_mask = (x >= 8.0) & (x <= 10.0)
    if np.any(fuv_mask):
        y = x[fuv_mask]
        a = -1.073 - 0.628 * (y - 8.0) + 0.137 * (y - 8.0)**2 - 0.070 * (y - 8.0)**3
        b = 13.670 + 4.257 * (y - 8.0) - 0.420 * (y - 8.0)**2 + 0.374 * (y - 8.0)**3
        k[fuv_mask] = a + b / R_V

    return k

def _extinction_calzetti00(wave: Union[float, np.ndarray], R_V: float = 4.05) -> Union[float, np.ndarray]:
    """
    Calzetti et al. (2000) extinction law for starburst galaxies.

    This function calculates the extinction curve k(lambda) = A(lambda) / E(B-V).
    The wavelength must be in Angstroms. Valid range: 1200-22000 Å.

    Args:
        wave: Wavelength(s) in Angstroms
        R_V: Total-to-selective extinction ratio (default: 4.05 for Calzetti law)

    Returns:
        The extinction curve value k(lambda)
        
    References:
        Calzetti et al. (2000), ApJ, 533, 682
    """
    wave_um = np.asarray(wave) / 10000.0  # convert to microns
    k = np.zeros_like(wave_um)

    # UV-Optical range (0.12 to 0.63 microns)
    mask1 = (wave_um >= 0.12) & (wave_um < 0.63)
    if np.any(mask1):
        k[mask1] = 2.659 * (-2.156 + 1.509/wave_um[mask1] - 0.198/wave_um[mask1]**2 + 0.011/wave_um[mask1]**3) + R_V

    # NIR range (0.63 to 2.2 microns)
    mask2 = (wave_um >= 0.63) & (wave_um <= 2.2)
    if np.any(mask2):
        k[mask2] = 2.659 * (-1.857 + 1.040/wave_um[mask2]) + R_V
        
    # Handle wavelengths outside the defined range
    if np.any(wave_um < 0.12) or np.any(wave_um > 2.2):
        logger.warning("Wavelengths outside the Calzetti law range (1200-22000 Angstroms) will have zero extinction")

    return k


def calculate_extinction(halpha_hbeta_ratio: Union[float, np.ndarray], 
                        target_wave: float, 
                        law: str = 'calzetti', 
                        R_V: Optional[float] = None) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Calculate extinction A(λ) at specific wavelength based on Hα/Hβ ratio in a vectorized manner.

    Args:
        halpha_hbeta_ratio: Observed Hα/Hβ flux ratio. Can be a single float, list, or NumPy array
        target_wave: Target wavelength for calculating extinction (Angstroms)
        law: Extinction law to use. Options: 'ccm89' or 'calzetti' (default: 'calzetti')
        R_V: Total-to-selective extinction ratio. If None, uses default values
             (3.1 for ccm89, 4.05 for calzetti)

    Returns:
        tuple: (A_lambda, E_B_V)
            - A_lambda: Extinction value at target wavelength (magnitudes)
            - E_B_V: Color excess E(B-V)
            Both are floats if input is scalar, arrays if input is array

    Raises:
        ValueError: If any valid values in the input ratio are below the intrinsic value of 2.86
        ValueError: If an unknown extinction law is specified
        RuntimeError: If k(Hβ) and k(Hα) are too similar to calculate E(B-V)
    """
    # Input processing and validation
    # Ensure input is NumPy array for vectorized operations
    ratio_obs = np.asarray(halpha_hbeta_ratio, dtype=np.float64)
    ratio_obs = np.nextafter(ratio_obs, np.inf)

    # Create a mask to identify all valid (non-NaN) values
    valid_mask = ~np.isnan(ratio_obs)

    # Among all valid values, check if any are below the intrinsic value
    if np.any(ratio_obs[valid_mask] < INTRINSIC_HA_HB_RATIO):
        raise ValueError(
            f"Input Hα/Hβ ratio contains values below the intrinsic minimum of {INTRINSIC_HA_HB_RATIO}"
        )

    # Select extinction law and R_V
    if law.lower() == 'ccm89':
        extinction_func = _extinction_ccm89
        if R_V is None:
            R_V = 3.1
    elif law.lower() == 'calzetti':
        extinction_func = _extinction_calzetti00
        if R_V is None:
            R_V = 4.05
    else:
        raise ValueError(f"Unknown extinction law '{law}'. Choose 'ccm89' or 'calzetti'")

    # Initialize output arrays
    # Create output arrays with same shape as input, filled with NaN
    # This ensures input positions with NaN naturally have NaN output
    E_B_V = np.full(ratio_obs.shape, np.nan)
    A_lambda = np.full(ratio_obs.shape, np.nan)
    
    # Only calculate for valid values
    calculable_mask = valid_mask
    
    # If no calculable values exist (e.g., all input is NaN), return directly
    if not np.any(calculable_mask):
        return A_lambda, E_B_V

    # Perform calculations
    # Get extinction curve k(λ) values at Balmer line wavelengths
    k_halpha = extinction_func(WAVE_HALPHA, R_V)
    k_hbeta = extinction_func(WAVE_HBETA, R_V)
    
    if abs(k_hbeta - k_halpha) < 1e-6:
        raise RuntimeError("k(Hβ) and k(Hα) values are too similar, cannot calculate E(B-V)")

    # Perform vectorized calculation for all calculable ratios
    # Formula: E(B-V) = 2.5 * log10(R_obs / R_int) / (k_Hβ - k_Hα)
    E_B_V[calculable_mask] = (2.5 / (k_hbeta - k_halpha)) * np.log10(
        ratio_obs[calculable_mask] / INTRINSIC_HA_HB_RATIO
    )
    
    # Calculate extinction at target wavelength: A(λ) = k(λ) * E(B-V)
    k_target = extinction_func(target_wave, R_V)
    A_lambda[calculable_mask] = k_target * E_B_V[calculable_mask]

    # If original input is a scalar, return scalars
    if ratio_obs.ndim == 0:
        return A_lambda.item(), E_B_V.item()
    
    return A_lambda, E_B_V