"""
Plot sky coverage in Mollweide projection with density-based masking.

Author: gx-jin
Date: 2025-12-15
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import binary_dilation, binary_erosion


def plot_sky_coverage(ra, dec, bins=100, threshold=1, color='gray', 
                        label='Coverage', center_ra=180, figsize=(8, 6),
                        save_path=None, show=True, dpi=100, return_stats=True,
                        smooth=True, smooth_iterations=2):
    """
    Plot coverage using 2D density map in Mollweide projection.
    Better for sky surveys that cover large areas.
    
    Parameters
    ----------
    ra : array-like
        Right Ascension coordinates in degrees
    dec : array-like
        Declination coordinates in degrees
    bins : int, optional
        Grid resolution (default: 100)
    threshold : int, optional
        Minimum number of sources per bin to consider covered (default: 1)
    color : str, optional
        Color for the coverage (default: 'blue')
    label : str, optional
        Label for legend (default: 'Coverage')
    center_ra : float, optional
        Central RA in degrees, range 0-360 (default: 180)
        This will be at the center of the plot
    figsize : tuple, optional
        Figure size (width, height) in inches (default: (14, 10))
    save_path : str, optional
        Path to save the figure. If None, figure is not saved (default: None)
    show : bool, optional
        Whether to display the figure (default: True)
    dpi : int, optional
        Resolution for saved figure (default: 100)
    return_stats : bool, optional
        Whether to return statistics dictionary (default: True)
    smooth : bool, optional
        Whether to apply morphological smoothing to coverage edges (default: True)
    smooth_iterations : int, optional
        Number of dilation/erosion iterations for smoothing (default: 2)
        Higher values create smoother but potentially larger coverage regions
    
    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object
    ax : matplotlib.axes.Axes
        The axes object
    stats : dict, optional
        Statistics dictionary (if return_stats=True) containing:
        - n_sources: Total number of input sources
        - coverage_percent: Percentage of sky bins covered
        - n_bins_covered: Number of bins with sources
        - ra_range: (min, max) RA range
        - dec_range: (min, max) Dec range
    
    Raises
    ------
    ValueError
        If input arrays are empty or have different lengths
        If center_ra is out of range [0, 360]
    
    Examples
    --------
    >>> ra = np.random.uniform(0, 360, 1000)
    >>> dec = np.random.uniform(-90, 90, 1000)
    >>> fig, ax, stats = plot_density_coverage_polar(ra, dec, bins=150, 
    ...                                              save_path='coverage.png')
    >>> print(f"Coverage: {stats['coverage_percent']:.1f}%")
    """
    # Input validation
    ra = np.asarray(ra)
    dec = np.asarray(dec)
    
    if ra.size == 0 or dec.size == 0:
        raise ValueError("Input arrays cannot be empty")
    
    if ra.shape != dec.shape:
        raise ValueError(f"RA and Dec must have same shape. Got RA: {ra.shape}, Dec: {dec.shape}")
    
    if not 0 <= center_ra <= 360:
        raise ValueError(f"center_ra must be in range [0, 360], got {center_ra}")
    
    if not np.all((dec >= -90) & (dec <= 90)):
        raise ValueError("Declination values must be in range [-90, 90]")
    
    if bins < 10:
        raise ValueError(f"bins must be at least 10, got {bins}")
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='mollweide')
    
    # Shift RA to center on center_ra and flip for astronomical convention
    # RA decreases from left to right
    ra_shifted = center_ra - ra
    ra_shifted = np.where(ra_shifted > 180, ra_shifted - 360, ra_shifted)
    ra_shifted = np.where(ra_shifted < -180, ra_shifted + 360, ra_shifted)
    
    # Convert to radians
    ra_rad = np.deg2rad(ra_shifted)
    dec_rad = np.deg2rad(dec)
    
    # Create 2D histogram
    H, xedges, yedges = np.histogram2d(ra_rad, dec_rad, bins=bins)
    
    # Create binary coverage mask
    coverage_mask = H >= threshold
    
    # Smooth the edges (optional)
    if smooth and smooth_iterations > 0:
        coverage_mask = binary_dilation(coverage_mask, iterations=smooth_iterations)
        coverage_mask = binary_erosion(coverage_mask, iterations=smooth_iterations)
    
    # Plot as contour
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    
    # Plot filled coverage area
    ax.contourf(coverage_mask.T, levels=[0.5, 1.5], 
                extent=extent, colors=[color], alpha=0.4)
    
    # Plot boundary (contour doesn't support label parameter directly)
    contour_lines = ax.contour(coverage_mask.T, levels=[0.5], extent=extent, 
                                colors=[color], linewidths=2)
    
    # Set labels
    ax.set_xlabel('RA (deg)', fontsize=12)
    ax.set_ylabel('DEC (deg)', fontsize=12)
    ax.set_title(f'Sky Coverage (Mollweide Projection, centered at RA={center_ra}°)', 
                 fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Customize x-axis tick labels to show proper RA (0-360)
    # RA decreases from LEFT to RIGHT (astronomy convention)
    xticks = ax.get_xticks()
    xtick_labels = []
    for tick in xticks:
        deg = center_ra - np.rad2deg(tick)
        # Normalize to 0-360
        while deg < 0:
            deg += 360
        while deg >= 360:
            deg -= 360
        xtick_labels.append(f'{deg:.0f}°')
    ax.set_xticklabels(xtick_labels)
    
    # Add legend using a proxy artist
    from matplotlib.patches import Patch
    legend_patch = Patch(facecolor=color, alpha=0.4, edgecolor=color, linewidth=2, label=label)
    ax.legend(handles=[legend_patch], loc='upper right', fontsize=11)
    
    plt.tight_layout()
    
    # Save figure if path provided
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    # Display figure if requested
    if show:
        plt.show()
    
    # Calculate and return statistics
    if return_stats:
        stats = {
            'n_sources': len(ra),
            'coverage_percent': np.sum(coverage_mask) / coverage_mask.size * 100,
            'n_bins_covered': np.sum(coverage_mask),
            'ra_range': (float(np.min(ra)), float(np.max(ra))),
            'dec_range': (float(np.min(dec)), float(np.max(dec)))
        }
        return fig, ax, stats
    else:
        return fig, ax

def main():
    """
    Example usage and testing function.
    """
    print("Generating test data...")
    
    # Generate random test data
    np.random.seed(42)
    n_points = 5000
    
    # Simulate a survey region
    ra = np.random.uniform(0, 120, n_points)
    dec = np.random.uniform(-30, 30, n_points)
    
    print(f"Plotting {n_points} points...")
    
    # Create plot
    fig, ax, stats = plot_sky_coverage(
        ra, dec, 
        bins=150, 
        threshold=2,
        color='red', 
        label='Survey Name', 
        center_ra=180,
        save_path=None,  # Set to filename to save
        show=True
    )
    
    # Print statistics
    print("\nCoverage Statistics:")
    print(f"  Total sources: {stats['n_sources']}")
    print(f"  Coverage: {stats['coverage_percent']:.2f}%")
    print(f"  Bins covered: {stats['n_bins_covered']}")
    print(f"  RA range: {stats['ra_range'][0]:.1f} - {stats['ra_range'][1]:.1f} deg")
    print(f"  Dec range: {stats['dec_range'][0]:.1f} - {stats['dec_range'][1]:.1f} deg")


if __name__ == "__main__":
    main()

