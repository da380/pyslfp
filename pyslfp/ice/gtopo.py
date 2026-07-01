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

from ..core import WATER_DENSITY, ICE_DENSITY
from .ice_models import BaseIceModel


class PresentDayHighResModel(BaseIceModel):
    """
    A static ice model representing the present-day (0 ka) Earth state using 
    two high-resolution NetCDF files (one for bedrock, one for ice thickness).

    To avoid spatial aliasing (ringing), the lmax of the output must match the native resolution of the input data.

    Note on registration: the native arrays are fed directly to
    ``SHGrid.from_array`` without resampling. ETOPO data is pixel/cell-centre
    registered, whereas a Driscoll-Healy grid is node/gridline registered (row 0
    on +90 deg, column 0 on lon 0). The values are therefore relabelled onto the
    DH nodes, i.e. shifted by half a grid cell (~0.04 deg at lmax=1079). This is
    negligible for the smooth global solve; downstream products that need to align
    with the source ETOPO should relabel coordinates back to the pixel centres.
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
        water_density: float = WATER_DENSITY,
        ice_density: float = ICE_DENSITY,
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
            water_density (float): Ocean water density (kg/m^3) for the grounding
                test. Defaults to the package constant; pass the EarthModel's
                ``raw_water_density`` to keep the flotation logic consistent.
            ice_density (float): Ice density (kg/m^3) for the grounding test.
                Defaults to the package constant; pass the EarthModel's
                ``raw_ice_density`` to stay consistent.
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

        # Physics constants (only their ratio matters for the grounding test).
        self._ice_density = ice_density
        self._water_density = water_density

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

        # Construct PySHTools Grids directly from the native arrays. The grid type
        # (lmax and extend state) is inferred from the array shape by from_array.
        topo_grid = SHGrid.from_array(topo_combined, grid=grid)
        ice_grid = SHGrid.from_array(ice_scaled, grid=grid)

        # Validate that the native data matches the requested grid. A mismatch here
        # means the input resolution or extend state is incompatible with the request.
        for name, g in (("Topography", topo_grid), ("Ice", ice_grid)):
            if g.lmax != target_lmax:
                raise ValueError(
                    f"{name} grid lmax ({g.lmax}) does not match target lmax "
                    f"({target_lmax}). Check the input data resolution."
                )
            if g.extend != extend:
                raise ValueError(
                    f"{name} grid extend ({g.extend}) does not match requested extend "
                    f"({extend}). The native data has shape {g.data.shape}; build the "
                    f"EarthModel with extend={g.extend} to match."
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