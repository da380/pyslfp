"""
Module for loading static, high-resolution present-day (0 ka) topography 
and ice thickness models.
"""

from __future__ import annotations
from typing import Tuple, Union
from pathlib import Path

import numpy as np
import xarray as xr
from pyshtools import SHGrid

from .ice_models import BaseIceModel


class PresentDayHighResModel(BaseIceModel):
    """
    A static ice model representing the present-day (0 ka) Earth state using 
    two high-resolution NetCDF files (one for bedrock, one for ice thickness).

    To avoid spatial aliasing (ringing), the lmax of the output must match the native resolution of the input data.
    """

    def __init__(
        self,
        topo_file: Union[str, Path],
        ice_file: Union[str, Path],
        /,
        *,
        topo_var: str = "elevation",
        ice_var: str = "thickness",
        lon_var: str = "lon",
        lat_var: str = "lat",
        length_scale: float = 1.0,
    ) -> None:
        """
        Initializes the static present-day model.

        Args:
            topo_file (str | Path): Path to the high-res bedrock NetCDF file.
            ice_file (str | Path): Path to the high-res ice thickness NetCDF file.
            topo_var (str): The variable name for topography.
            ice_var (str): The variable name for ice thickness.
            lon_var (str): The variable name for longitude in both files.
            lat_var (str): The variable name for latitude in both files.
            length_scale (float): Scaling factor to non-dimensionalize outputs.
        """
        super().__init__(length_scale=length_scale)

        self._topo_file = Path(topo_file)
        self._ice_file = Path(ice_file)

        if not self._topo_file.exists():
            raise FileNotFoundError(f"Topography data file not found: {self._topo_file}")
        if not self._ice_file.exists():
            raise FileNotFoundError(f"Ice data file not found: {self._ice_file}")

        print(f"Loading high-resolution bedrock from {self._topo_file.name}...")
        topo_data = xr.open_dataset(self._topo_file)
        # Flip latitude to be North-to-South (descending)
        topo_data = topo_data.sortby(lat_var, ascending=False)
        # Transpose to ensure (lat, lon) order
        topo_data = topo_data.transpose(lat_var, lon_var)
        self._topo_array = topo_data[topo_var].values
        
        print(f"Loading high-resolution ice thickness from {self._ice_file.name}...")
        ice_data = xr.open_dataset(self._ice_file)
        # Apply the exact same flip to the ice data
        ice_data = ice_data.sortby(lat_var, ascending=False)
        ice_data = ice_data.transpose(lat_var, lon_var)
        
        # Replace NaNs over ocean/land safely to 0 meters of ice
        self._ice_array = np.nan_to_num(ice_data[ice_var].values, nan=0.0)

        # Physics constants
        self._ice_density = 917.0 #todo - dont hard code?
        self._water_density = 1028.0

    def get_ice_thickness_and_topography(
        self,
        date: float,
        target_lmax: int,
        /,
        *,
        grid: str = "DH",
        sampling: int = 1,
        extend: bool = True,
    ) -> Tuple[SHGrid, SHGrid]:
        """
        Returns the scaled ice thickness and bedrock topography.
        """
        # Enforce that this model is only valid for modern day
        if abs(date) > 1e-5:
            raise ValueError(
                f"PresentDayHighResModel only supports date=0.0 ka. "
                f"Requested date: {date} ka."
            )

        # Scale the native arrays directly
        topo_scaled = self._topo_array / self.length_scale
        ice_scaled = self._ice_array / self.length_scale

        # Determine where the ice is firmly grounded on the solid earth.
        rho_i = self._ice_density
        rho_w = self._water_density
        is_grounded = (topo_scaled > 0) | (rho_w * -topo_scaled <= rho_i * ice_scaled)

        # Combine grounded ice with topography
        topo_combined = np.where(
            is_grounded,
            topo_scaled + ice_scaled,
            topo_scaled,
        )

        # --- Evaluate and enforce the requested 'extend' state ---
        nlat = ice_scaled.shape[0]
        is_currently_extended = (nlat % 2 != 0)

        def apply_extend_choice(arr: np.ndarray) -> np.ndarray:
            if extend and not is_currently_extended:
                # Add a 360E column by wrapping the 0E column
                arr = np.pad(arr, ((0, 0), (0, 1)), mode='wrap')
                # Take the mean of the lowest latitude band to represent 90S.
                south_pole_value = np.mean(arr[-1, :])
                south_pole_row = np.full((1, arr.shape[1]), south_pole_value)
                arr = np.vstack((arr, south_pole_row))
                return arr
            elif not extend and is_currently_extended:
                # Strip the redundant 90S row and 360E column
                return arr[:-1, :-1]
            return arr

        topo_combined = apply_extend_choice(topo_combined)
        ice_scaled = apply_extend_choice(ice_scaled)
        
        # Construct PySHTools Grids directly from the padded/trimmed arrays
        topo_grid = SHGrid.from_array(topo_combined, grid=grid)
        ice_grid = SHGrid.from_array(ice_scaled, grid=grid)

        # Make sure the lmax matches
        assert topo_grid.lmax == target_lmax, (
            f"Topography grid lmax ({topo_grid.lmax}) does not match target lmax ({target_lmax})."
        )
        assert ice_grid.lmax == target_lmax, (
            f"Ice grid lmax ({ice_grid.lmax}) does not match target lmax ({target_lmax})."
        )

        return ice_grid, topo_grid

    def get_ice_thickness_and_sea_level(
        self,
        date: float,
        target_lmax: int,
        /,
        *,
        grid: str = "DH",
        sampling: int = 1,
        extend: bool = True,
    ) -> Tuple[SHGrid, SHGrid]:
        """
        Returns the scaled ice thickness and sea level, 
        calculating flotation.
        """
        # This cascades the `extend` logic automatically. 
        # The grids returned here will already have the correct shape.
        ice_thickness, topography = self.get_ice_thickness_and_topography(
            date, target_lmax, grid=grid, sampling=sampling, extend=extend
        )
        
        sea_level = SHGrid.from_array(
            np.where(
                topography.data < 0,
                -topography.data,
                -topography.data + ice_thickness.data,
            ),
            grid=grid,
        )

        return ice_thickness, sea_level