"""
Module defining the Regions mixin class for spatial masking and dataset handling.
"""

from __future__ import annotations
import warnings
from typing import Optional, List, Union, Any, Tuple

import numpy as np
import geopandas as gpd
import regionmask
import shapely
import xarray as xr
from shapely.affinity import translate
from cartopy import crs as ccrs
from pyproj import Transformer
from pyshtools import SHGrid

from pyslfp.data import DATADIR, ensure_data
from .water_bodies import landlocked_mask, landlocked_names


# The longest edge, in the units of the CRS (metres for the polar stereographic
# basins), left whole when polygons in a projected CRS are converted to
# longitude and latitude by `_to_lonlat`.
_MAX_SEGMENT_LENGTH = 10_000.0


def _to_lonlat(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Returns a GeoDataFrame with its polygons in longitude and latitude
    (EPSG:4326), converting those drawn in a projected CRS so that they stay
    faithful where they cross the antimeridian or contain a pole.

    Converted vertex by vertex, a ring that crosses the antimeridian jumps
    between +180 and -180 degrees and crosses itself, and a ring that winds
    round a pole cannot close. A polygon whose longitudes span less than 180
    degrees does neither, and is converted vertex by vertex. Any other is
    converted ring by ring (see `_ring_to_lonlat`): with its longitudes kept
    continuous, closed along the pole if it winds round one, and cut at the
    antimeridian into parts within [-180, 180]. The edges are first divided
    into segments no longer than `_MAX_SEGMENT_LENGTH`, because an edge
    straight in the projection is curved in longitude and latitude.
    """
    if gdf.crs is None or gdf.crs.is_geographic:
        return gdf.to_crs(epsg=4326)

    to_lonlat = Transformer.from_crs(gdf.crs, "EPSG:4326", always_xy=True)
    from_lonlat = Transformer.from_crs("EPSG:4326", gdf.crs, always_xy=True)
    # The poles with a finite image in the CRS, which a ring may wind round.
    poles = []
    for pole_lat in (-90.0, 90.0):
        x, y = from_lonlat.transform(0.0, pole_lat)
        if np.isfinite(x) and np.isfinite(y):
            poles.append((pole_lat, shapely.Point(x, y)))

    def convert(xy: np.ndarray) -> np.ndarray:
        return np.column_stack(to_lonlat.transform(xy[:, 0], xy[:, 1]))

    geometries = []
    for geometry in gdf.geometry:
        direct, by_ring = [], []
        for polygon in shapely.get_parts(
            shapely.segmentize(geometry, _MAX_SEGMENT_LENGTH)
        ):
            lonlat = shapely.transform(polygon, convert)
            xmin, _, xmax, _ = lonlat.bounds
            if xmax - xmin < 180.0:
                direct.append(lonlat)
                continue
            lonlat = _ring_to_lonlat(polygon.exterior, to_lonlat, poles)
            if polygon.interiors:
                lonlat = lonlat.difference(
                    shapely.union_all(
                        [
                            _ring_to_lonlat(interior, to_lonlat, poles)
                            for interior in polygon.interiors
                        ]
                    )
                )
            by_ring.append(lonlat)
        # The parts of a valid multipolygon are disjoint and stay so when
        # converted directly; only those converted ring by ring are merged in.
        lonlat = shapely.MultiPolygon(direct)
        if by_ring:
            lonlat = shapely.union_all([lonlat, *by_ring])
        geometries.append(_repaired(lonlat))

    return gpd.GeoDataFrame(
        gdf.drop(columns=gdf.geometry.name), geometry=geometries, crs="EPSG:4326"
    )


def _ring_to_lonlat(
    ring: shapely.LinearRing,
    to_lonlat: Transformer,
    poles: List[Tuple[float, shapely.Point]],
) -> shapely.Geometry:
    """
    Returns the area a ring in a projected CRS encloses, in longitude and
    latitude and within [-180, 180]. `poles` holds the latitude and the image
    in the CRS of each pole that the ring may wind round.
    """
    x, y = np.asarray(ring.coords)[:, :2].T
    lon, lat = to_lonlat.transform(x, y)
    lon = np.rad2deg(np.unwrap(np.deg2rad(lon)))

    if abs(lon[-1] - lon[0]) > 180.0:
        # The ring winds once round a pole: it is closed along the pole, at
        # the latitude of the pole it encloses.
        enclosed = shapely.Polygon(ring)
        pole_lat = next(
            (lat_ for lat_, point in poles if enclosed.contains(point)), None
        )
        if pole_lat is None:
            raise ValueError("A ring winds round a pole that it does not enclose.")
        lon = np.concatenate([lon, [lon[-1], lon[0]]])
        lat = np.concatenate([lat, [pole_lat, pole_lat]])

    polygon = _repaired(shapely.Polygon(np.column_stack([lon, lat])))
    if polygon.is_empty:
        # The ring enclosed next to no area, and has collapsed.
        return polygon

    # Cut at the antimeridian, moving each part by whole turns into [-180, 180].
    xmin, _, xmax, _ = polygon.bounds
    parts = []
    for turn in range(
        int(np.floor((xmin + 180.0) / 360.0)), int(np.ceil((xmax - 180.0) / 360.0)) + 1
    ):
        part = polygon.intersection(
            shapely.box(360.0 * turn - 180.0, -90.0, 360.0 * turn + 180.0, 90.0)
        )
        parts.append(translate(part, xoff=-360.0 * turn))
    return _polygonal(shapely.union_all(parts))


def _repaired(geometry: shapely.Geometry) -> shapely.Geometry:
    """Returns a geometry, repaired if it is invalid. Converted to longitude and
    latitude, a ring that encloses next to no area, such as the slivers that
    dissolving the Greenland basins leaves, can collapse, and parts that all
    but touch can cross. The repair keeps the area the rings enclose and drops
    what has collapsed."""
    if geometry.is_valid:
        return geometry
    return shapely.make_valid(geometry, method="structure", keep_collapsed=False)


def _polygonal(geometry: shapely.Geometry) -> shapely.Geometry:
    """Returns the polygons of the result of a union, without the lines and
    points it can hold where the parts it joined met along an edge. Those
    polygons are disjoint, and are gathered without a further union."""
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    # A collection may hold multipolygons as well as polygons.
    polygons = [
        polygon
        for part in shapely.get_parts(geometry)
        for polygon in shapely.get_parts(part)
        if polygon.geom_type == "Polygon"
    ]
    if len(polygons) == 1:
        return polygons[0]
    return shapely.MultiPolygon(polygons)


class Regions:
    """
    Mixin class providing spatial region masks and boundary plotting.

    This class provides a suite of methods to project physical fields onto
    specific geographic regions (e.g., Antarctica, Greenland, river basins,
    and ocean basins). It handles the lazy loading of shapefile datasets
    and uses the `regionmask` library to create binary masks on spherical
    harmonic grids.

    Note:
        This class is used as a mixin for `EarthState`.
        It expects the child class to provide `lats()`, `lons()`, `lmax`,
        `grid`, and `extend` properties.
    """

    # ==================================================================== #
    #                  1. Initialization & Lazy Loaders                    #
    # ==================================================================== #

    def __init__(self) -> None:
        """Initialises the Regions mixin with built-in AR6 region definitions."""
        self._ar6_regions = regionmask.defined_regions.ar6.all

        # Placeholders for custom datasets (lazy loaded via properties)
        self._imbie_ant_gdf: Optional[gpd.GeoDataFrame] = None
        self._imbie_ant_regions: Optional[regionmask.Regions] = None
        self._mouginot_grl_gdf: Optional[gpd.GeoDataFrame] = None
        self._mouginot_grl_regions: Optional[regionmask.Regions] = None
        self._hydrobasins_gdf: Optional[gpd.GeoDataFrame] = None
        self._hydrobasins_regions: Optional[regionmask.Regions] = None
        self._iho_seas_gdf: Optional[gpd.GeoDataFrame] = None
        self._iho_seas_regions: Optional[regionmask.Regions] = None
        self._ne_ocean_regions: Optional[regionmask.Regions] = None
        self._gtng_gdf: Optional[gpd.GeoDataFrame] = None
        self._gtng_regions: Optional[regionmask.Regions] = None
        self._rgi7_glaciers: Optional[xr.Dataset] = None

        # Per-dataset cache of rasterised masks on this grid (see _dataset_masks).
        # Excluded from pickling so that worker processes receive a small object.
        self._mask_cache: dict[str, Tuple[List[Any], np.ndarray]] = {}

    def __getstate__(self) -> dict:
        """Drops the mask cache and the glacier table when pickling; both are
        rebuilt on demand."""
        state = self.__dict__.copy()
        state["_mask_cache"] = {}
        state["_rgi7_glaciers"] = None
        return state

    @property
    def imbie_ant_regions(self) -> regionmask.Regions:
        """IMBIE2 Antarctic drainage basins (Rignot et al., 2011).

        The basins are drawn in polar stereographic coordinates (EPSG:3031),
        and the masks and boundary plots of this class are computed from them
        in that CRS. The regions returned here hold the same basins in
        longitude and latitude, converted by `_to_lonlat` so that E-Ep, which
        crosses the antimeridian, is cut there, and Jpp-K, which contains the
        South Pole, is closed round it. Their masks agree with
        `imbie_ant_projection` but for points on the boundaries.
        """
        if self._imbie_ant_regions is None:
            ensure_data("IMBIE_ANT")
            path = DATADIR / "ANT_Basins_IMBIE2" / "ANT_Basins_IMBIE2_v1.6.shp"
            gdf = gpd.read_file(path)
            self._imbie_ant_gdf = gdf[
                gdf["Subregion"].notna() & (gdf["Subregion"] != "")
            ]
            self._imbie_ant_regions = regionmask.from_geopandas(
                _to_lonlat(self._imbie_ant_gdf),
                names="Subregion",
                name="IMBIE_ANT",
            )
        return self._imbie_ant_regions

    @property
    def mouginot_grl_regions(self) -> regionmask.Regions:
        """Greenland drainage basins (Mouginot et al., 2019).

        As for `imbie_ant_regions`, the basins are kept in the polar
        stereographic coordinates of the file (EPSG:3413) for the masks and
        boundary plots of this class, and the regions returned here hold them
        in longitude and latitude, converted by `_to_lonlat`.
        """
        if self._mouginot_grl_regions is None:
            ensure_data("MOUGINOT_GRL")
            path = DATADIR / "Greenland_Basins" / "Greenland_Basins_PS_v1.4.2.shp"
            # Dissolved in the CRS of the file, where the merged basins are
            # valid polygons.
            self._mouginot_grl_gdf = (
                gpd.read_file(path).dissolve(by="SUBREGION1").reset_index()
            )
            self._mouginot_grl_regions = regionmask.from_geopandas(
                _to_lonlat(self._mouginot_grl_gdf),
                names="SUBREGION1",
                name="Mouginot_GRL",
            )
        return self._mouginot_grl_regions

    @property
    def hydrobasins_regions(self) -> regionmask.Regions:
        """Level 3 Hydrological Basins (HydroBASINS/HydroSHEDS)."""
        if self._hydrobasins_regions is None:
            ensure_data("HYDRO")
            path = DATADIR / "HydroBasins" / "HydroBASINS_L3_combined.shp"
            self._hydrobasins_gdf = gpd.read_file(path)
            self._hydrobasins_gdf["HYBAS_ID"] = self._hydrobasins_gdf[
                "HYBAS_ID"
            ].astype(str)
            self._hydrobasins_regions = regionmask.from_geopandas(
                self._hydrobasins_gdf, names="HYBAS_ID", name="HydroBASINS_L3"
            )
        return self._hydrobasins_regions

    @property
    def iho_seas_regions(self) -> regionmask.Regions:
        """IHO World Seas (Marine Regions, v3)."""
        if self._iho_seas_regions is None:
            ensure_data("IHO_SEAS")
            path = DATADIR / "World_Seas_IHO_v3" / "World_Seas_IHO_v3.shp"
            self._iho_seas_gdf = gpd.read_file(path).to_crs(epsg=4326)
            self._iho_seas_regions = regionmask.from_geopandas(
                self._iho_seas_gdf, names="NAME", name="IHO_Seas"
            )
        return self._iho_seas_regions

    @property
    def gtng_regions(self) -> regionmask.Regions:
        """GTN-G first-order glacier regions (GTN-G, 2023), the regions of the
        Randolph Glacier Inventory 7.0.

        Numbered 1 to 20 and named by their full names. Region 5, Greenland,
        covers the ice sheet as well as its periphery; region 19 takes in the
        Antarctic islands and the floating shelves, region 20 the grounded
        mainland.
        """
        if self._gtng_regions is None:
            ensure_data("RGI7")
            path = DATADIR / "RGI7" / "regions" / "RGI2000-v7.0-o1regions.shp"
            gdf = gpd.read_file(path).to_crs(epsg=4326)
            # Region 10 is stored in two parts, either side of the antimeridian.
            gdf = gdf.dissolve(by="o1region").reset_index()
            gdf["number"] = gdf["o1region"].astype(int)
            self._gtng_gdf = gdf
            self._gtng_regions = regionmask.from_geopandas(
                gdf, numbers="number", names="full_name", name="GTN-G"
            )
        return self._gtng_regions

    @property
    def rgi7_glaciers(self) -> xr.Dataset:
        """The glaciers of the Randolph Glacier Inventory 7.0 (RGI 7.0
        Consortium, 2023), one record each: centroid `latitude` and `longitude`
        in degrees, `area` in square metres and GTN-G first-order region
        `o1region`, among others."""
        if self._rgi7_glaciers is None:
            ensure_data("RGI7")
            with xr.open_dataset(DATADIR / "RGI7" / "rgi7_glaciers.nc") as table:
                self._rgi7_glaciers = table[
                    ["latitude", "longitude", "area", "o1region"]
                ].load()
        return self._rgi7_glaciers

    @property
    def ne_ocean_regions(self) -> regionmask.Regions:
        """Built-in Natural Earth ocean basins (v5.1.2)."""
        if self._ne_ocean_regions is None:
            self._ne_ocean_regions = (
                regionmask.defined_regions.natural_earth_v5_1_2.ocean_basins_50
            )
        return self._ne_ocean_regions

    # ==================================================================== #
    #                    2. Universal API Routers                          #
    # ==================================================================== #

    def list_all_regions(self) -> dict[str, List[str]]:
        """
        Returns a dictionary mapping every dataset key to a list of its
        available region names.

        Warning: Calling this will trigger the lazy-loading of ALL
        underlying shapefiles if they haven't been downloaded/parsed yet.
        """
        return {
            "AR6 (IPCC Climate Regions)": sorted(self._ar6_regions.names),
            "IMBIE (Antarctica)": self.list_imbie_ant_regions(),
            "Mouginot (Greenland)": self.list_mouginot_grl_regions(),
            "IHO (World Seas)": self.list_iho_seas(),
            "HydroBASINS (Level 3)": self.list_hydrobasins(),
            "Natural Earth (Oceans)": self.list_ne_oceans(),
            "GTN-G (Glacier Regions)": self.list_gtng_regions(),
            "Landlocked depressions": list(landlocked_names()),
        }

    def get_projection(
        self, regions: Union[str, List[str]], /, *, value: float = np.nan
    ) -> SHGrid:
        """
        A universal projection router. Takes a single region name or a list of
        region names, automatically locates them across all available datasets
        (AR6, IHO, HydroBASINS, IMBIE, Mouginot, Natural Earth, GTN-G), and
        returns a unified mask.

        Args:
            regions: A single region name or list of region names.
            value: The value to assign outside the unified mask. Defaults to NaN.
        """
        if isinstance(regions, str):
            regions = [regions]

        lats, lons = self.lats(), self.lons()
        accumulated_mask = np.zeros((len(lats), len(lons)), dtype=bool)

        lookup_methods = [
            self.regionmask_projection,
            self.iho_sea_projection,
            self.hydrobasin_projection,
            self.imbie_ant_projection,
            self.mouginot_grl_projection,
            self.ne_ocean_projection,
            self.gtng_projection,
        ]

        for region in regions:
            matched = False

            if region in landlocked_names():
                mask_grid = self.landlocked_projection(value=0.0, names=[region])
                accumulated_mask = accumulated_mask | (mask_grid.data == 1.0)
                continue

            for lookup_method in lookup_methods:
                try:
                    mask_grid = lookup_method(region, value=0.0)
                    accumulated_mask = accumulated_mask | (mask_grid.data == 1.0)
                    matched = True
                    break
                except ValueError:
                    continue

            if not matched:
                raise ValueError(
                    f"Universal lookup failed: Region '{region}' could not be found "
                    f"in AR6, IHO, HydroBASINS, IMBIE, Mouginot, Natural Earth or "
                    f"GTN-G."
                )

        final_data = np.where(accumulated_mask, 1.0, value)
        return SHGrid.from_array(final_data, grid=self.grid)

    def plot_boundaries(
        self,
        ax: Any,
        regions: Union[str, List[str]],
        /,
        **kwargs,
    ) -> None:
        """
        A universal boundary plotting router.
        """
        if isinstance(regions, str):
            regions = [regions]

        grouped = {
            "AR6": [],
            "IHO": [],
            "HYDRO": [],
            "ANT": [],
            "GRL": [],
            "NE_OCEAN": [],
            "GTNG": [],
        }

        for r in regions:
            if r in landlocked_names() or r == "Glaciers":
                warnings.warn(f"'{r}' is a gridded mask and has no boundaries to plot.")
                continue

            def check_and_add(dataset_obj, key, name):
                try:
                    dataset_obj.map_keys(name)
                    grouped[key].append(name)
                    return True
                except KeyError:
                    return False

            if check_and_add(self._ar6_regions, "AR6", r):
                continue
            if check_and_add(self.iho_seas_regions, "IHO", r):
                continue
            if check_and_add(self.hydrobasins_regions, "HYDRO", r):
                continue
            if check_and_add(self.imbie_ant_regions, "ANT", r):
                continue
            if check_and_add(self.mouginot_grl_regions, "GRL", r):
                continue
            if check_and_add(self.ne_ocean_regions, "NE_OCEAN", r):
                continue
            if check_and_add(self.gtng_regions, "GTNG", r):
                continue

            raise ValueError(
                f"Universal plot failed: Region '{r}' not found in any dataset."
            )

        # Repackage line arguments cleanly for regionmask plotting methods
        rm_kwargs = kwargs.copy()
        line_kws = rm_kwargs.pop("line_kws", {})

        # Pop all common Matplotlib styling arguments into line_kws
        if "edgecolor" in rm_kwargs:
            line_kws["color"] = rm_kwargs.pop("edgecolor")
        if "color" in rm_kwargs:
            line_kws["color"] = rm_kwargs.pop("color")
        if "linewidth" in rm_kwargs:
            line_kws["linewidth"] = rm_kwargs.pop("linewidth")
        if "lw" in rm_kwargs:
            line_kws["linewidth"] = rm_kwargs.pop("lw")
        if "zorder" in rm_kwargs:
            line_kws["zorder"] = rm_kwargs.pop("zorder")
        if "alpha" in rm_kwargs:
            line_kws["alpha"] = rm_kwargs.pop("alpha")
        if "linestyle" in rm_kwargs:
            line_kws["linestyle"] = rm_kwargs.pop("linestyle")
        if "ls" in rm_kwargs:
            line_kws["linestyle"] = rm_kwargs.pop("ls")

        if line_kws:
            rm_kwargs["line_kws"] = line_kws

        # Regionmask datasets get the safely repackaged kwargs
        if grouped["AR6"]:
            self.plot_ar6_boundaries(ax, region_names=grouped["AR6"], **rm_kwargs)

        if grouped["NE_OCEAN"]:
            self.plot_ne_ocean_boundaries(
                ax, region_names=grouped["NE_OCEAN"], **rm_kwargs
            )

        # Geopandas datasets can safely accept the raw, standard matplotlib kwargs
        if grouped["IHO"]:
            self.plot_iho_sea_boundaries(ax, region_names=grouped["IHO"], **kwargs)
        if grouped["HYDRO"]:
            self.plot_hydrobasin_boundaries(ax, region_ids=grouped["HYDRO"], **kwargs)
        if grouped["ANT"]:
            self.plot_imbie_ant_boundaries(ax, region_names=grouped["ANT"], **kwargs)
        if grouped["GRL"]:
            self.plot_mouginot_grl_boundaries(ax, region_names=grouped["GRL"], **kwargs)
        if grouped["GTNG"]:
            self.plot_gtng_boundaries(ax, region_names=grouped["GTNG"], **kwargs)

    # ==================================================================== #
    #                         3. Listing Methods                           #
    # ==================================================================== #

    def list_imbie_ant_regions(self) -> List[str]:
        """List available IMBIE Antarctic subregions."""
        return sorted(self.imbie_ant_regions.names)

    def list_mouginot_grl_regions(self) -> List[str]:
        """List available Greenland subregions."""
        return sorted(self.mouginot_grl_regions.names)

    def list_hydrobasins(self) -> List[str]:
        """List available HydroBASINS IDs (Level 3)."""
        return sorted(self.hydrobasins_regions.names)

    def list_iho_seas(self) -> List[str]:
        """List available IHO Sea names."""
        return sorted(self.iho_seas_regions.names)

    def list_ne_oceans(self) -> List[str]:
        """List available Natural Earth ocean basins."""
        return sorted(self.ne_ocean_regions.names)

    def list_gtng_regions(self) -> List[str]:
        """List the GTN-G first-order glacier regions, in numerical order."""
        return list(self.gtng_regions.names)

    # ==================================================================== #
    #                        4. Projection Methods                         #
    # ==================================================================== #

    def _apply_regionmask(
        self, dataset_key: str, region_names: Union[str, List[str]], value: float
    ) -> SHGrid:
        """Internal helper to apply a regionmask to the current grid."""
        # The polygons in the CRS of the file, with their name column, for the
        # datasets drawn in a projected CRS.
        native = None
        if dataset_key == "ANT":
            rm_obj = self.imbie_ant_regions
            native = (self._imbie_ant_gdf, "Subregion")
        elif dataset_key == "GRL":
            rm_obj = self.mouginot_grl_regions
            native = (self._mouginot_grl_gdf, "SUBREGION1")
        elif dataset_key == "HYDRO":
            rm_obj = self.hydrobasins_regions
        elif dataset_key == "OCEAN":
            rm_obj = self.iho_seas_regions
        elif dataset_key == "NE_OCEAN":
            rm_obj = self.ne_ocean_regions
        elif dataset_key == "GTNG":
            rm_obj = self.gtng_regions
        else:
            raise ValueError(
                "dataset_key must be 'ANT', 'GRL', 'HYDRO', 'OCEAN', 'NE_OCEAN' "
                "or 'GTNG'"
            )

        if isinstance(region_names, str):
            region_names = [region_names]

        region_ids = []
        for name in region_names:
            try:
                region_ids.append(rm_obj.map_keys(name))
            except KeyError as exc:
                raise ValueError(
                    f"Region '{name}' not found in {dataset_key}."
                ) from exc

        region_keys, packed_masks = self._dataset_masks(dataset_key, rm_obj, native)
        # On extended grids the final longitude column is a redundant copy of the
        # first (360E == 0E), so the masks only cover the unique columns.
        nlon = len(self.lons()) - 1 if self.extend else len(self.lons())
        nlat = len(self.lats())

        valid_rows = [
            region_keys.index(rid) for rid in region_ids if rid in region_keys
        ]

        if valid_rows:
            specific_layers = np.unpackbits(
                packed_masks[valid_rows], axis=-1, count=nlon
            ).astype(bool)
            combined_layer = np.any(specific_layers, axis=0)

            if not np.any(combined_layer):
                warnings.warn(
                    f"Regions '{region_names}' in {dataset_key} contain no grid points "
                    f"at lmax={self.lmax}. Consider increasing resolution.",
                    UserWarning,
                )
        else:
            combined_layer = np.zeros((nlat, nlon), dtype=bool)

        mask_data = np.where(combined_layer, 1.0, value)
        if self.extend:
            mask_data = np.hstack((mask_data, mask_data[:, 0:1]))

        return SHGrid.from_array(mask_data, grid=self.grid)

    def _dataset_masks(
        self,
        dataset_key: str,
        rm_obj: regionmask.Regions,
        native: Optional[Tuple[gpd.GeoDataFrame, str]] = None,
    ) -> Tuple[List[Any], np.ndarray]:
        """
        Returns the rasterised masks of every region in a dataset on this grid.

        Rasterising is the expensive step and depends only on the grid, so the
        result is computed once per dataset and cached, bit-packed along
        longitude to keep the memory footprint small (about one byte per
        eight grid points per region).

        Args:
            dataset_key: The key under which the masks are cached.
            rm_obj: The regions of the dataset in longitude and latitude.
            native: For a dataset drawn in a projected CRS, its polygons in
                that CRS and the column holding the region names. The masks
                are then computed in that CRS (see `_masks_in_native_crs`),
                and `rm_obj` only supplies the region keys.

        Returns:
            A tuple of the region keys (in row order) and a uint8 array of
            shape (n_regions, nlat, ceil(nlon / 8)) holding the packed masks.
        """
        cached = self._mask_cache.get(dataset_key)
        if cached is not None:
            return cached

        lons, lats = self.lons(), self.lats()
        # On extended grids the final longitude column is a redundant copy of the
        # first, so only the unique columns are rasterised.
        mask_lons = lons[:-1] if self.extend else lons
        lon_mesh, lat_mesh = np.meshgrid(mask_lons, lats)

        if (
            native is not None
            and native[0].crs is not None
            and native[0].crs.is_projected
        ):
            gdf, name_column = native
            region_keys, masks = self._masks_in_native_crs(
                rm_obj, gdf, name_column, lon_mesh, lat_mesh
            )
        else:
            lon_mesh_180 = np.where(lon_mesh > 180, lon_mesh - 360, lon_mesh)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", category=UserWarning, message=".*overlapping regions.*"
                )
                # Regions with no grid points are kept, so that
                # `_apply_regionmask` warns when one is requested.
                mask_3d = rm_obj.mask_3D(
                    lon_mesh_180, lat_mesh, wrap_lon=False, drop=False
                )
            region_keys = list(mask_3d.region.values)
            masks = mask_3d.values.astype(bool)

        packed = np.packbits(masks, axis=-1)
        self._mask_cache[dataset_key] = (region_keys, packed)
        return region_keys, packed

    @staticmethod
    def _masks_in_native_crs(
        rm_obj: regionmask.Regions,
        gdf: gpd.GeoDataFrame,
        name_column: str,
        lon_mesh: np.ndarray,
        lat_mesh: np.ndarray,
    ) -> Tuple[List[Any], np.ndarray]:
        """
        Rasterises regions drawn in a projected CRS by carrying the grid points
        into that CRS and testing them against the polygons there.

        Converted to longitude and latitude vertex by vertex, a polygon that
        crosses the antimeridian has a ring that jumps between +180 and -180
        degrees and crosses itself, and one that contains a pole has a ring
        that cannot close around it. A point-in-polygon test in that plane then
        selects the complement of the region over a band of latitudes, or
        misses a cap about the pole. In the CRS the polygons were drawn in,
        neither the antimeridian nor the pole is special, and each edge stays
        straight in the projection it was drawn in.

        Returns:
            A tuple of the region keys of `rm_obj` and a boolean array of shape
            (n_regions, nlat, nlon) holding the masks in the same order.
        """
        transformer = Transformer.from_crs("EPSG:4326", gdf.crs, always_xy=True)
        x, y = transformer.transform(lon_mesh, lat_mesh)
        # The opposite pole maps to infinity in a polar projection.
        finite = np.isfinite(x) & np.isfinite(y)

        geometries = dict(zip(gdf[name_column], gdf.geometry))
        region_keys = list(rm_obj.numbers)
        masks = np.zeros((len(region_keys),) + x.shape, dtype=bool)
        for row, name in enumerate(rm_obj.names):
            geometry = geometries[name]
            shapely.prepare(geometry)
            # Only the points within the bounding box are tested.
            xmin, ymin, xmax, ymax = geometry.bounds
            candidates = finite & (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
            masks[row][candidates] = shapely.contains_xy(
                geometry, x[candidates], y[candidates]
            )
        return region_keys, masks

    def regionmask_projection(
        self, region_names: Union[str, List[str]], /, *, value: float = np.nan
    ) -> SHGrid:
        """Returns a binary mask for one or more IPCC AR6 regions."""
        if isinstance(region_names, str):
            region_names = [region_names]

        region_ids = []
        for name in region_names:
            try:
                region_ids.append(self._ar6_regions.map_keys(name))
            except KeyError as exc:
                raise ValueError(
                    f"Region '{name}' not found in the AR6 dataset."
                ) from exc

        cached = self._mask_cache.get("AR6")
        if cached is None:
            lons, lats = self.lons(), self.lats()
            # See _dataset_masks: only the unique longitude columns are masked.
            mask_lons = lons[:-1] if self.extend else lons
            cached = self._ar6_regions.mask(mask_lons, lats).values
            self._mask_cache["AR6"] = cached
        combined_layer = np.isin(cached, region_ids)

        masked_data = np.where(combined_layer, 1.0, value)
        if self.extend:
            masked_data = np.hstack((masked_data, masked_data[:, 0:1]))
        return SHGrid.from_array(masked_data, grid=self.grid)

    def imbie_ant_projection(
        self, region_name: str, /, *, value: float = np.nan
    ) -> SHGrid:
        """Project a specific IMBIE Antarctic basin."""
        return self._apply_regionmask("ANT", region_name, value)

    def mouginot_grl_projection(
        self, region_name: str, /, *, value: float = np.nan
    ) -> SHGrid:
        """Project a specific Mouginot Greenland basin."""
        return self._apply_regionmask("GRL", region_name, value)

    def hydrobasin_projection(
        self, region_id: str, /, *, value: float = np.nan
    ) -> SHGrid:
        """Project a specific Level 3 Hydrological Basin ID."""
        return self._apply_regionmask("HYDRO", region_id, value)

    def iho_sea_projection(
        self, region_name: str, /, *, value: float = np.nan
    ) -> SHGrid:
        """Project a specific IHO Sea area."""
        return self._apply_regionmask("OCEAN", region_name, value)

    def ne_ocean_projection(
        self, region_name: str, /, *, value: float = np.nan
    ) -> SHGrid:
        """Project a Natural Earth ocean basin."""
        return self._apply_regionmask("NE_OCEAN", region_name, value)

    def gtng_projection(self, region_name: str, /, *, value: float = np.nan) -> SHGrid:
        """Project a GTN-G first-order glacier region."""
        return self._apply_regionmask("GTNG", region_name, value)

    # --- Static & Convenience Projections ---

    def greenland_projection(self, /, *, value: float = np.nan) -> SHGrid:
        """Greenland projection using AR6 boundaries."""
        return self.regionmask_projection("Greenland/Iceland", value=value)

    def west_antarctic_projection(self, /, *, value: float = np.nan) -> SHGrid:
        """West Antarctic projection using AR6 boundaries."""
        return self.regionmask_projection("W.Antarctica", value=value)

    def east_antarctic_projection(self, /, *, value: float = np.nan) -> SHGrid:
        """East Antarctic projection using AR6 boundaries."""
        return self.regionmask_projection("E.Antarctica", value=value)

    def antarctic_projection(self, /, *, value: float = np.nan) -> SHGrid:
        """Antarctic projection using AR6 boundaries."""
        return self.west_antarctic_projection(
            value=value
        ) + self.east_antarctic_projection(value=value)

    def landlocked_projection(
        self,
        /,
        *,
        value: float = np.nan,
        names: Optional[List[str]] = None,
        threshold: float = 0.5,
    ) -> SHGrid:
        """
        Returns a grid that is 1 over the present-day landlocked depressions
        and `value` elsewhere: land below sea level that is cut off from the
        ocean, the Caspian, the Dead Sea, Qattara, the beds of lakes below sea
        level and the rest, from the ETOPO 2022 bedrock at two arc-minutes
        (`pyslfp.core.water_bodies`). A node is landlocked when the depressions
        cover more than `threshold` of its cell. Passed as an `EarthState`'s
        `land`, it holds them as land whatever the flotation.

        Args:
            value: The value to assign elsewhere. Defaults to NaN.
            names: The named depressions to include (the "Landlocked
                depressions" of `list_all_regions`); all, named or not, if
                None.
            threshold: The covered fraction above which a node is landlocked.
        """
        mask = landlocked_mask(
            self.lats(),
            self.lons(),
            extend=self.extend,
            names=names,
            threshold=threshold,
        )
        return SHGrid.from_array(np.where(mask, 1.0, value), grid=self.grid)

    # ==================================================================== #
    #                         5. Plotting Methods                          #
    # ==================================================================== #

    def _plot_gdf_boundaries(
        self,
        ax: Any,
        gdf: gpd.GeoDataFrame,
        name_column: str,
        region_names: Optional[Union[str, List[str]]],
        **kwargs,
    ) -> Any:
        """Internal helper to filter and plot GeoDataFrame boundaries.

        The merged boundary is handed to cartopy as a geometry, which
        projects it into the axes' projection once and reuses the result
        each time the figure is drawn. Drawn as a collection of paths
        instead, every vertex of these detailed coastlines would be
        projected again at every draw, and a figure with constrained layout
        is drawn several times. Returns the axes.

        The boundary is given to cartopy in the CRS of the GeoDataFrame, so
        that basins drawn in polar stereographic coordinates are projected
        from there, with their edges straight in that projection, and those
        that cross the antimeridian or contain a pole are drawn whole. The
        cartopy projection built from such a CRS has no usable bounds, which
        projecting lines does not need; filled polygons would.
        """
        if region_names is not None:
            gdf = gdf[gdf[name_column].isin(np.atleast_1d(region_names))]

        boundary = gdf.geometry.union_all().boundary

        if gdf.crs is None or gdf.crs.is_geographic:
            crs = ccrs.PlateCarree()
        else:
            crs = ccrs.Projection(gdf.crs)

        kwargs.pop("line_kws", None)
        if "color" in kwargs:
            kwargs.setdefault("edgecolor", kwargs.pop("color"))
        kwargs.setdefault("edgecolor", "black")
        kwargs.setdefault("linewidth", 1.0)

        ax.add_geometries([boundary], crs=crs, facecolor="none", **kwargs)
        return ax

    def plot_ar6_boundaries(
        self,
        ax: Any,
        /,
        *,
        region_names: Optional[Union[str, List[str]]] = None,
        **kwargs,
    ) -> Any:
        """Plot AR6 region boundaries onto a Cartopy axis."""
        if region_names is not None:
            if isinstance(region_names, str):
                region_names = [region_names]
            idxs = [self._ar6_regions.map_keys(r) for r in region_names]
            return self._ar6_regions[idxs].plot(ax=ax, add_label=False, **kwargs)
        return self._ar6_regions.plot(ax=ax, add_label=False, **kwargs)

    def plot_ne_ocean_boundaries(
        self,
        ax: Any,
        /,
        *,
        region_names: Optional[Union[str, List[str]]] = None,
        **kwargs,
    ) -> Any:
        """Plot Natural Earth ocean boundaries onto a Cartopy axis."""
        if region_names is not None:
            if isinstance(region_names, str):
                region_names = [region_names]
            idxs = [self._ne_ocean_regions.map_keys(r) for r in region_names]
            return self._ne_ocean_regions[idxs].plot(ax=ax, add_label=False, **kwargs)
        return self._ne_ocean_regions.plot(ax=ax, add_label=False, **kwargs)

    def plot_imbie_ant_boundaries(
        self,
        ax: Any,
        /,
        *,
        region_names: Optional[Union[str, List[str]]] = None,
        **kwargs,
    ) -> Any:
        """Plot IMBIE Antarctic basin boundaries onto a Cartopy axis."""
        _ = self.imbie_ant_regions  # Trigger lazy loading
        return self._plot_gdf_boundaries(
            ax, self._imbie_ant_gdf, "Subregion", region_names, **kwargs
        )

    def plot_mouginot_grl_boundaries(
        self,
        ax: Any,
        /,
        *,
        region_names: Optional[Union[str, List[str]]] = None,
        **kwargs,
    ) -> Any:
        """Plot Greenland basin boundaries onto a Cartopy axis."""
        _ = self.mouginot_grl_regions  # Trigger lazy loading
        return self._plot_gdf_boundaries(
            ax, self._mouginot_grl_gdf, "SUBREGION1", region_names, **kwargs
        )

    def plot_gtng_boundaries(
        self,
        ax: Any,
        /,
        *,
        region_names: Optional[Union[str, List[str]]] = None,
        **kwargs,
    ) -> Any:
        """Plot GTN-G glacier region boundaries onto a Cartopy axis."""
        _ = self.gtng_regions  # Trigger lazy loading
        return self._plot_gdf_boundaries(
            ax, self._gtng_gdf, "full_name", region_names, **kwargs
        )

    def plot_hydrobasin_boundaries(
        self,
        ax: Any,
        /,
        *,
        region_ids: Optional[Union[str, List[str]]] = None,
        **kwargs,
    ) -> Any:
        """Plot hydrological basin boundaries onto a Cartopy axis."""
        _ = self.hydrobasins_regions  # Trigger lazy loading
        return self._plot_gdf_boundaries(
            ax, self._hydrobasins_gdf, "HYBAS_ID", region_ids, **kwargs
        )

    def plot_iho_sea_boundaries(
        self,
        ax: Any,
        /,
        *,
        region_names: Optional[Union[str, List[str]]] = None,
        **kwargs,
    ) -> Any:
        """Plot IHO sea boundaries onto a Cartopy axis."""
        _ = self.iho_seas_regions  # Trigger lazy loading
        return self._plot_gdf_boundaries(
            ax, self._iho_seas_gdf, "NAME", region_names, **kwargs
        )

    # ==================================================================== #
    #                    6. Composite Ice Groupings                        #
    # ==================================================================== #

    def ice_basin_groupings(self, /, *, scheme: str = "individual") -> List[List[str]]:
        """
        Provides predefined sensible groupings of ice sheet basins.

        Args:
            scheme (str): The grouping scheme to use ('individual', 'ice_sheets',
                          'macro_regions', 'grl_focused', 'ant_focused').
        """
        ant_names = [f"ANT_{name}" for name in self.list_imbie_ant_regions()]
        grl_names = [f"GRL_{name}" for name in self.list_mouginot_grl_regions()]

        if scheme == "individual":
            return [[name] for name in ant_names + grl_names]
        elif scheme == "ice_sheets":
            return [ant_names, grl_names]
        elif scheme == "macro_regions":
            wais = ["ANT_F-G", "ANT_G-H", "ANT_H-Hp"]
            ap = ["ANT_I-Ipp", "ANT_Ipp-J", "ANT_J-Jpp"]
            eais = [n for n in ant_names if n not in wais and n not in ap]
            return [wais, eais, ap, grl_names]
        elif scheme == "grl_focused":
            return [ant_names] + [[name] for name in grl_names]
        elif scheme == "ant_focused":
            return [[name] for name in ant_names] + [grl_names]
        else:
            raise ValueError(f"Unknown grouping scheme: '{scheme}'")

    def grouped_ice_projections(
        self, /, *, groupings: Optional[Union[str, List[List[str]]]] = None
    ) -> Tuple[List[SHGrid], List[str]]:
        """
        Returns combined SHGrid masks and labels for regional basin groupings.

        Args:
            groupings: A scheme name or a custom list of lists of prefixed region names.
        """
        if isinstance(groupings, str):
            groupings = self.ice_basin_groupings(scheme=groupings)

        if groupings is None:
            groupings = self.ice_basin_groupings(scheme="individual")

        combined_masks = []
        combined_labels = []

        for group in groupings:
            if not group:
                continue

            accumulated_data = None
            reference_grid = None

            for name in group:
                if name.startswith("ANT_"):
                    m = self.imbie_ant_projection(name[4:], value=0.0)
                elif name.startswith("GRL_"):
                    m = self.mouginot_grl_projection(name[4:], value=0.0)
                else:
                    raise ValueError(
                        f"Unknown region '{name}'. Must start with 'ANT_' or 'GRL_'."
                    )

                if accumulated_data is None:
                    accumulated_data = m.data.copy()
                    reference_grid = m
                else:
                    accumulated_data += m.data

            combined_grid = reference_grid.copy()
            combined_grid.data = accumulated_data

            combined_masks.append(combined_grid)
            combined_labels.append(" + ".join(group))

        return combined_masks, combined_labels
