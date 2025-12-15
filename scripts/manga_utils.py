import os
import requests
import shutil
from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt
import urllib.request
from PIL import Image
from typing import Tuple, Optional
import logging

###############################################################################
# Constants

c = 2.99792458e5  # speed of light, km/s

# Sky line wavelength range (Angstrom)
SKY_LINE_MIN = 5570
SKY_LINE_MAX = 5586

# Central region radius in units of FWHM
CENTRAL_REGION_FWHM = 1.5

# User agent for HTTP requests
USER_AGENT = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:80.0) Gecko/20100101 Firefox/80.0'

# SDSS DR17 base URLs
SDSS_DR17_BASE = 'https://data.sdss.org/sas/dr17'
DAP_VERSION = 'v3_1_1/3.1.0'

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

################################################################################


def download_logcube(plate: int, ifudesign: int, 
                     daptype='SPX', save_dir='./', quiet=True, ):
    """Download the MaNGA DAP LOGCUBE file to given path, version SDSS DR17,
        SSP MaSTAR.

    Args:
        plate (int): MaNGA PLATE
        ifudesign (int): MaNGA IFUDESIGN 
        daptype (str, optional): 'SPX', 'VOR10', or 'HYB10'. Default = 'SPX'.
        save_dir (str, optional): Directory for saving. Default = current path.
        quiet (bool, optional): Print result or not. Default is not.
    """
          
    if not os.path.exists(save_dir):
        raise FileNotFoundError(f"Directory does not exist: {save_dir}")
    
    save_loc = f'{save_dir}/manga-{plate}-{ifudesign}-LOGCUBE-{daptype}-MILESHC-MASTARSSP.fits.gz'
    if os.path.exists(save_loc):
        if not quiet:
            logger.info('File already exists')
        return
    
    logcube_url = (f'{SDSS_DR17_BASE}/manga/spectro/analysis/{DAP_VERSION}/'
                   f'{daptype}-MILESHC-MASTARSSP/{plate}/{ifudesign}/'
                   f'manga-{plate}-{ifudesign}-LOGCUBE-{daptype}-MILESHC-MASTARSSP.fits.gz')
    
    headers = {'User-Agent': USER_AGENT}
    try:
        with requests.get(logcube_url, headers=headers, stream=True) as r:
            r.raise_for_status()
            with open(save_loc, 'wb') as f:
                shutil.copyfileobj(r.raw, f)
        if not quiet:
            logger.info(f"File downloaded: {save_loc}")
    except requests.RequestException as e:
        raise RuntimeError(f"Failed to download file: {e}") from e


def stack_logcube(mode: str, region: str,
                  plate: Optional[int] = None, ifudesign: Optional[int] = None, 
                  cubefile: Optional[str] = None, mapsfile: Optional[str] = None,
                  rmin: float = 0., rmax: float = -1., 
                  pamin: float = 0., pamax: float = 360., 
                  recustom: float = -1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stack DAP LOGCUBE spectra based on given morphology mode.

    Args:
        mode (str): 'online' or 'local'.
        region (str): Type of stacked region. Supported: 'all', 'cen', 'rering', 'pasector'.
        plate (int, optional): Plate number, only for 'online' mode. Defaults to None.
        ifudesign (int, optional): IFU number, only for 'online' mode. Defaults to None.
        cubefile (str, optional): File path for LOGCUBE file, only for 'local' mode. Defaults to None.
        mapsfile (str, optional): File path for MAPS file, only for 'local' mode. Defaults to None.
        rmin (float, optional): For 'rering' or 'pasector' mode, the inner radius of the ring or sector region. Defaults to 0.0.
        rmax (float, optional): For 'rering' or 'pasector' mode, the outer radius of the ring region. Will be changed to resolution if remax<fwhm. Defaults to -1.0.
        pamin (float, optional): For 'pasector' mode, the start PA in clockwise direction. Defaults to 0.0.
        pamax (float, optional): For 'pasector' mode, the end PA in clockwise direction. Defaults to 360.0.
        recustom (float, optional): For 'rering' mode, the 1 unit radius in arcsec. Must be positive number.
        
    Returns:
        tuple: (wavelength, stacked_flux, error, n_spectra)
            - wavelength: observed wavelength array
            - stacked_flux: stacked spectra
            - error: 1-sigma error
            - n_spectra: number of spectra used for stacking along the wavelength
    """    
    valid_regions = ['all', 'cen', 'rering', 'pasector']
    if region not in valid_regions:
        raise ValueError(f"Stack region should be one of {valid_regions}, got '{region}'")
    
    if mode == 'online':
        if plate is None or ifudesign is None:
            raise ValueError("'plate' and 'ifudesign' are required for online mode")
        
        headers = {'User-Agent': USER_AGENT}
        locurl = (f'{SDSS_DR17_BASE}/manga/spectro/analysis/{DAP_VERSION}/'
                  f'SPX-MILESHC-MASTARSSP/{plate}/{ifudesign}/manga-{plate}-{ifudesign}')
        
        try:
            with requests.get(locurl + '-LOGCUBE-SPX-MILESHC-MASTARSSP.fits.gz',
                              headers=headers) as cube_response:
                cube_response.raise_for_status()
                hducube = fits.open(cube_response.content)
        except requests.RequestException as e:
            raise RuntimeError(f'Failed to download LOGCUBE file for {plate}-{ifudesign}') from e
        
        try:
            with requests.get(locurl + '-MAPS-SPX-MILESHC-MASTARSSP.fits.gz',
                              headers=headers) as maps_response:
                maps_response.raise_for_status()
                hdumaps = fits.open(maps_response.content)
        except requests.RequestException as e:
            hducube.close()
            raise RuntimeError(f'Failed to download MAPS file for {plate}-{ifudesign}') from e
            
    elif mode == 'local':
        if cubefile is None or mapsfile is None:
            raise ValueError("'cubefile' and 'mapsfile' are required for local mode")
        try:
            hducube = fits.open(cubefile)
            hdumaps = fits.open(mapsfile)
        except IOError as e:
            raise RuntimeError(f"Failed to open local files: {e}") from e
    else:
        raise ValueError(f"'mode' should be 'online' or 'local', got '{mode}'")
    try:  
        wave = hducube['WAVE'].data
        flux = hducube['FLUX'].data
        ivar = hducube['IVAR'].data
        mask = hducube['MASK'].data
        remap = hdumaps['SPX_ELLCOO'].data[1, :, :]
        pamap = hdumaps['SPX_ELLCOO'].data[3, :, :]
        rfwhm = hdumaps[0].header['RFWHM'] / 2.0
    except (KeyError, IndexError) as e:
        hducube.close()
        hdumaps.close()
        raise RuntimeError(f"Invalid LOGCUBE or MAPS file structure: {e}") from e

    try:
        bta = 1.0 - hdumaps[0].header['ECOOELL']
        padap = hdumaps[0].header['ECOOPA']
    except KeyError:
        bta = 1.0
        padap = 0.0
        logger.warning("No valid ellipticity measurement, using default values")

    arcmap = hdumaps['SPX_ELLCOO'].data[0, :, :]
    mapmaxarc, mapmaxre = np.nanmax(arcmap), np.nanmax(remap)
    rmax = rmax if rmax > 0 else np.max([mapmaxarc, mapmaxre])
    roundmap = np.sqrt((np.cos(pamap / 180.0 * np.pi) * arcmap)**2 + 
                       (np.sin(pamap / 180.0 * np.pi) * arcmap * bta)**2)

    if region == 'all':
        rcut = remap >= 0
    elif region == 'cen':
        rcut = roundmap <= CENTRAL_REGION_FWHM
    elif region == 'rering':
        if (rmax * mapmaxarc / mapmaxre) < rfwhm:
            logger.warning("'rmax' is smaller than the resolution!")
        if recustom > 0:
            remap = arcmap / recustom
        rcut = (remap <= rmax) & (remap >= rmin)
    elif region == 'pasector':
        if pamax <= pamin:
            hducube.close()
            hdumaps.close()
            raise ValueError("'pamax' must be greater than 'pamin' (clockwise direction)")
        
        if (rmax * mapmaxarc / mapmaxre) < rfwhm:
            logger.warning("'rmax' is smaller than the resolution! Returning empty spectra.")
        
        pamap = np.mod(pamap + padap, 360.0) - pamin        
        rcut = ((remap <= rmax) & (remap >= rmin) & (roundmap >= rfwhm) & 
                (((pamap >= 0) & (pamap <= (pamax - pamin))) | 
                 ((pamap >= 180.0) & (pamap <= (pamax - pamin + 180.0)))))
    
    nstack = np.sum(rcut)
    
    try:
        if nstack == 0:
            logger.warning("No spectra found in defined region! Returning empty spectra.")
            nan_array = np.full_like(wave, np.nan)
            zero_int_array = np.zeros_like(wave, dtype=int)
            return wave, nan_array, nan_array, zero_int_array
        
        # Mask sky line
        flux[mask > 0] = np.nan
        ivar[mask > 0] = np.nan
        
        # Calculate stacked spectra
        goodspec = np.sum(~np.isnan(flux[:, rcut]), axis=1)
        sky_mask = (wave >= SKY_LINE_MIN) & (wave <= SKY_LINE_MAX)
        goodspec[sky_mask] = 0
        
        fluxstack = np.nanmean(flux[:, rcut], axis=1) * goodspec
        errstack = np.sqrt(np.nanmean(1. / ivar[:, rcut], axis=1) * goodspec)
        
        fluxstack[sky_mask] = np.nan
        errstack[sky_mask] = np.nan
        
        return wave, fluxstack, errstack, goodspec
    finally:
        hducube.close()
        hdumaps.close()  


def plot_gri_image(plate: int, ifudesign: int) -> None:
    """Plot the gri color image of a MaNGA galaxy.
    
    Args:
        plate: MaNGA PLATE number
        ifudesign: MaNGA IFUDESIGN number
    """
    url = f'{SDSS_DR17_BASE}/manga/spectro/redux/v3_1_1/{plate}/images/{ifudesign}.png'
    try:
        with urllib.request.urlopen(url) as response:
            image = Image.open(response)
            plt.figure(figsize=(3, 3), layout='compressed', frameon=False)
            plt.imshow(image)
            plt.axis('off')
            plt.show()
    except Exception as e:
        raise RuntimeError(f"Failed to load image for {plate}-{ifudesign}: {e}") from e
        
         
def plot_manga_edge(ax, ifu: int, color: str = 'k', ls: str = '--', lw: float = 2) -> None:
    """Plot the hexagonal edge of a MaNGA IFU bundle.
    
    Args:
        ax: Matplotlib axes object
        ifu: IFU bundle size (19, 37, 61, 91, or 127)
        color: Line color (default: 'k')
        ls: Line style (default: '--')
        lw: Line width (default: 2)
    """
    asx1 = np.linspace(-17, -8.5, 10)
    asx2 = np.linspace(-8.5, 8.5, 10)
    asx3 = np.linspace(8.5, 17, 100)
    asy1 = (asx1) * (3**0.5) + 29.44486
    asy2 = (-3**0.5) * (asx1) - 29.44486
    asy3 = (asx2) * 0 + 14.72243
    asy4 = (asx2) * 0 - 14.72243
    asy5 = (asx3) * (-3**0.5) + 29.44486
    asy6 = (asx3) * (3**0.5) - 29.44486

    bsx1 = np.linspace(-14.5, -7.25, 10)
    bsx2 = np.linspace(-7.25, 7.25, 10)
    bsx3 = np.linspace(7.25, 14.5, 10)
    bsy1 = (bsx1) * (3**0.5) + 25.1147367
    bsy2 = (-3**0.5) * (bsx1) - 25.1147367
    bsy3 = (bsx2) * 0 + 12.557368
    bsy4 = (bsx2) * 0 - 12.557368
    bsy5 = (bsx3) * (-3**0.5) + 25.1147367
    bsy6 = (bsx3) * (3**0.5) - 25.1147367

    csx1 = np.linspace(-12, -6, 100)
    csx2 = np.linspace(-6, 6, 100)
    csx3 = np.linspace(6, 12, 100)
    csy1 = (csx1) * (3**0.5) + 20.7846
    csy2 = (-3**0.5) * (csx1) - 20.7846
    csy3 = (csx2) * 0 + 10.3923
    csy4 = (csx2) * 0 - 10.3923
    csy5 = (csx3) * (-3**0.5) + 20.7846
    csy6 = (csx3) * (3**0.5) - 20.7846

    dsx1 = np.linspace(-9.5, -4.75, 100)
    dsx2 = np.linspace(-4.75, 4.75, 100)
    dsx3 = np.linspace(4.75, 9.5, 100)
    dsy1 = (dsx1) * (3**0.5) + 16.45448
    dsy2 = (-3**0.5) * (dsx1) - 16.45448
    dsy3 = (dsx2) * 0 + 8.22724
    dsy4 = (dsx2) * 0 - 8.22724
    dsy5 = (dsx3) * (-3**0.5) + 16.45448
    dsy6 = (dsx3) * (3**0.5) - 16.45448

    esx1 = np.linspace(-7, -3.5, 100)
    esx2 = np.linspace(-3.5, 3.5, 100)
    esx3 = np.linspace(3.5, 7.0, 100)
    esy1 = (esx1) * (3**0.5) + 12.12435565
    esy2 = (-3**0.5) * (esx1) - 12.12435565
    esy3 = (esx2) * 0 + 6.0622
    esy4 = (esx2) * 0 - 6.0622
    esy5 = (esx3) * (-3**0.5) + 12.12435565
    esy6 = (esx3) * (3**0.5) - 12.12435565

    frames = {
        127: [asx1, asx2, asx3, asy1, asy2, asy3, asy4, asy5, asy6],
        91: [bsx1, bsx2, bsx3, bsy1, bsy2, bsy3, bsy4, bsy5, bsy6],
        61: [csx1, csx2, csx3, csy1, csy2, csy3, csy4, csy5, csy6],
        37: [dsx1, dsx2, dsx3, dsy1, dsy2, dsy3, dsy4, dsy5, dsy6],
        19: [esx1, esx2, esx3, esy1, esy2, esy3, esy4, esy5, esy6],
    }
    
    # Extract IFU size from the ifu parameter
    ifu_size = None
    ifu_str = str(ifu)
    for size in frames.keys():
        if str(size) in ifu_str:
            ifu_size = size
            break
    
    if ifu_size is None:
        raise ValueError(f"Invalid IFU size: {ifu}. Must contain one of: 19, 37, 61, 91, 127")
    
    frame = frames[ifu_size]
    for i in range(6):
        ax.plot(frame[int(i / 2)], frame[i + 3], color=color, linestyle=ls, linewidth=lw)