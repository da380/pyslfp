"""
Test suite for the Regions mixin class.
"""

import pytest
import numpy as np
from unittest.mock import patch
from pyshtools import SHGrid
import regionmask
import geopandas as gpd
from cartopy import crs as ccrs
from pyproj import Transformer
from shapely.geometry import Point, Polygon

from unittest.mock import MagicMock
from pyslfp.core import EarthModel
from pyslfp.core.regions import Regions, _to_lonlat


# ==================================================================== #
#                          Host Class & Fixtures                       #
# ==================================================================== #


class MockRegionHost(EarthModel, Regions):
    """
    A lightweight host class combining EarthModel (for spatial grids/coords)
    and Regions (the mixin being tested) for pure isolation.
    """

    def __init__(self, lmax=64, extend=True):
        EarthModel.__init__(self, lmax, grid="DH", extend=extend)
        Regions.__init__(self)


@pytest.fixture
def region_engine():
    """Provides a low-resolution host instance."""
    return MockRegionHost(lmax=64)


@pytest.fixture
def non_extended_region_engine():
    """Provides a low-resolution host instance on a non-extended grid."""
    return MockRegionHost(lmax=64, extend=False)


@pytest.fixture
def mock_gdf():
    """Provides a tiny GeoDataFrame with fake polygons to bypass shapefile loading."""
    # Create two simple 10x10 degree boxes
    p1 = Polygon([(0, 0), (0, 10), (10, 10), (10, 0)])
    p2 = Polygon([(20, 20), (20, 30), (30, 30), (30, 20)])

    # Populate the columns expected by all the different loaders
    gdf = gpd.GeoDataFrame(
        {
            "Subregion": ["AntA", "AntB"],  # IMBIE
            "SUBREGION1": ["GrlA", "GrlB"],  # Mouginot
            "HYBAS_ID": ["101", "102"],  # HydroBASINS
            "NAME": ["SeaA", "SeaB"],  # IHO Seas
            "o1region": ["01", "02"],  # GTN-G
            "full_name": ["GlacA", "GlacB"],  # GTN-G
            "geometry": [p1, p2],
        },
        crs="EPSG:4326",
    )

    return gdf


@pytest.fixture
def polar_gdf():
    """
    Provides two basins in polar stereographic coordinates (EPSG:3031), as the
    IMBIE basins are drawn: a cap about the South Pole bounded by 80S, and a
    band from 72S to 78S and from 170E to 170W, across the antimeridian.
    Neither has a faithful outline in longitude and latitude.
    """
    to_polar = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)

    cap_lons = np.arange(0.0, 360.0, 1.0)
    cap = Polygon(zip(*to_polar.transform(cap_lons, np.full_like(cap_lons, -80.0))))

    band_lons = np.arange(170.0, 190.5, 0.5)
    band = Polygon(
        zip(
            *to_polar.transform(
                np.concatenate([band_lons, band_lons[::-1]]),
                np.concatenate(
                    [np.full_like(band_lons, -72.0), np.full_like(band_lons, -78.0)]
                ),
            )
        )
    )

    return gpd.GeoDataFrame(
        {"Subregion": ["Cap", "Band"], "geometry": [cap, band]}, crs="EPSG:3031"
    )


# ==================================================================== #
#                  1. Static & Built-in Projections                    #
# ==================================================================== #


def test_gtng_regions(region_engine):
    """The GTN-G glacier regions load, list in numerical order, project and
    are found by the universal router."""
    names = region_engine.list_gtng_regions()
    assert len(names) == 20
    assert names[0] == "Alaska" and names[4] == "Greenland Periphery"
    alaska = region_engine.gtng_projection("Alaska", value=0)
    assert isinstance(alaska, SHGrid)
    assert np.all((alaska.data == 0) | (alaska.data == 1))
    assert np.sum(alaska.data) > 0
    np.testing.assert_array_equal(
        region_engine.get_projection("Alaska", value=0).data, alaska.data
    )
    assert "GTN-G (Glacier Regions)" in region_engine.list_all_regions()


def test_rgi7_glaciers_table(region_engine):
    """The glacier table holds positions, areas and regions."""
    table = region_engine.rgi7_glaciers
    assert {"latitude", "longitude", "area", "o1region"} <= set(table.data_vars)
    assert table.sizes["glacier"] > 0
    assert np.all(table["area"].values > 0)


def test_landlocked_projection(region_engine):
    """The landlocked depressions: the Caspian among them, the named ones a
    part of the whole, and none of the seas joined to the ocean through
    narrow straits."""
    every = region_engine.landlocked_projection(value=0)
    caspian = region_engine.landlocked_projection(value=0, names=["Caspian Sea"])
    assert isinstance(every, SHGrid)
    assert np.all((every.data == 0) | (every.data == 1))
    assert np.sum(caspian.data) > 0
    assert np.all(every.data >= caspian.data)
    lats, lons = region_engine.lats(), region_engine.lons()

    def at(lat, lon):
        i = np.argmin(np.abs(lats - lat))
        j = np.argmin(np.abs(lons - lon))
        return every.data[i, j]

    assert at(42.0, 50.5) == 1  # the Caspian
    for lat, lon in ((43.0, 34.0), (35.0, 18.0), (20.0, 38.5), (58.0, 20.0)):
        assert at(lat, lon) == 0  # Black Sea, Mediterranean, Red Sea, Baltic
    assert "Caspian Sea" in region_engine.list_all_regions()["Landlocked depressions"]
    with pytest.raises(ValueError, match="landlocked"):
        region_engine.landlocked_projection(names=["Lake Atlantis"])


@pytest.mark.slow
def test_ar6_regionmask_projections(region_engine):
    """Test built-in regionmask (AR6) conveniences and error handling."""
    grl_proj = region_engine.greenland_projection(value=0)
    wais_proj = region_engine.west_antarctic_projection(value=0)
    eais_proj = region_engine.east_antarctic_projection(value=0)

    for proj in [grl_proj, wais_proj, eais_proj]:
        assert np.all((proj.data == 0) | (proj.data == 1))

    # Greenland and West Antarctica should not overlap
    assert np.max(grl_proj.data * wais_proj.data) == 0

    with pytest.raises(ValueError, match="not found in the AR6 dataset"):
        region_engine.regionmask_projection("Atlantis")


@pytest.mark.slow
def test_ar6_regionmask_projection_non_extended(
    region_engine, non_extended_region_engine
):
    """AR6 masks on a non-extended grid match the extended masks at shared points."""
    extended = region_engine.greenland_projection(value=0)
    non_extended = non_extended_region_engine.greenland_projection(value=0)

    assert non_extended.extend is False
    assert np.array_equal(non_extended.data, extended.data[:-1, :-1])


@pytest.mark.slow
def test_ne_ocean_projections(region_engine):
    """Test Natural Earth built-in ocean regions."""
    oceans = region_engine.list_ne_oceans()
    assert len(oceans) > 0

    # Project the first available ocean
    proj = region_engine.ne_ocean_projection(oceans[0], value=0)
    assert np.all((proj.data == 0) | (proj.data == 1))


# ==================================================================== #
#                  2. Dynamic Shapefile Loading & Routing              #
# ==================================================================== #


@patch("pyslfp.core.regions.ensure_data")
@patch("pyslfp.core.regions.gpd.read_file")
def test_shapefile_lazy_loading(mock_read_file, mock_ensure, region_engine, mock_gdf):
    """
    Test that shapefile datasets lazily load and trigger the downloader.
    We use the real mock_gdf to satisfy regionmask's strict type checking.
    """
    # 1. Setup the mock to return the real GeoDataFrame from gpd.read_file
    mock_read_file.return_value = mock_gdf

    # We must patch 'to_crs', 'dissolve', and 'reset_index' on the mock_gdf itself
    # because the code calls these methods. We make them return 'self' (the gdf).
    with (
        patch.object(gpd.GeoDataFrame, "to_crs", return_value=mock_gdf),
        patch.object(gpd.GeoDataFrame, "dissolve", return_value=mock_gdf),
        patch.object(gpd.GeoDataFrame, "reset_index", return_value=mock_gdf),
    ):
        # 2. Trigger IMBIE load
        # (Regions.imbie_ant_regions)
        ant_regions = region_engine.list_imbie_ant_regions()
        assert "AntA" in ant_regions
        mock_ensure.assert_any_call("IMBIE_ANT")

        # 3. Trigger Mouginot load
        # (Regions.mouginot_grl_regions)
        grl_regions = region_engine.list_mouginot_grl_regions()
        assert "GrlA" in grl_regions
        mock_ensure.assert_any_call("MOUGINOT_GRL")


@patch("pyslfp.core.regions.ensure_data")
@patch("pyslfp.core.regions.gpd.read_file")
def test_shapefile_projection_routing(
    mock_read_file, mock_ensure, region_engine, polar_gdf
):
    """
    Test that _apply_regionmask correctly extracts the region from the
    generated regionmask object and creates a valid SHGrid.
    """
    # Setup mocks
    mock_read_file.return_value = polar_gdf

    # Request a specific region projection
    proj = region_engine.imbie_ant_projection("Band", value=0)

    assert isinstance(proj, SHGrid)
    assert np.all((proj.data == 0) | (proj.data == 1))

    # Error routing
    with pytest.raises(ValueError, match="not found in ANT"):
        region_engine.imbie_ant_projection("FakeBasin")


@patch("pyslfp.core.regions.ensure_data")
@patch("pyslfp.core.regions.gpd.read_file")
def test_shapefile_projection_non_extended(
    mock_read_file, mock_ensure, region_engine, non_extended_region_engine, polar_gdf
):
    """
    Test that _apply_regionmask on a non-extended grid returns a non-extended
    SHGrid matching the extended mask without its redundant row and column.
    """
    mock_read_file.return_value = polar_gdf

    for name in ["Cap", "Band"]:
        extended = region_engine.imbie_ant_projection(name, value=0)
        non_extended = non_extended_region_engine.imbie_ant_projection(name, value=0)

        assert non_extended.extend is False
        assert non_extended.data.shape == (extended.nlat - 1, extended.nlon - 1)
        assert np.array_equal(non_extended.data, extended.data[:-1, :-1])


@patch("pyslfp.core.regions.ensure_data")
@patch("pyslfp.core.regions.gpd.read_file")
def test_projected_basins_about_pole_and_across_antimeridian(
    mock_read_file, mock_ensure, region_engine, polar_gdf
):
    """
    Test that basins drawn in a polar CRS are masked in that CRS, so that one
    containing the pole and one crossing the antimeridian come out whole.
    """
    mock_read_file.return_value = polar_gdf
    lon_mesh, lat_mesh = np.meshgrid(region_engine.lons(), region_engine.lats())

    # The cap covers every point south of its edge, the pole included.
    cap = region_engine.imbie_ant_projection("Cap", value=0).data == 1
    assert np.all(cap[lat_mesh < -81.0])
    assert not np.any(cap[lat_mesh > -79.0])

    # The band covers the points either side of 180 degrees, and no others.
    band = region_engine.imbie_ant_projection("Band", value=0).data == 1
    inside = (
        (lat_mesh > -77.5)
        & (lat_mesh < -72.5)
        & (lon_mesh > 171.0)
        & (lon_mesh < 189.0)
    )
    outside = (
        (lat_mesh > -71.0)
        | (lat_mesh < -79.0)
        | (lon_mesh < 169.0)
        | (lon_mesh > 191.0)
    )
    assert np.any(inside[:, lon_mesh[0] < 180.0])
    assert np.any(inside[:, lon_mesh[0] > 180.0])
    assert np.all(band[inside])
    assert not np.any(band[outside])


def test_to_lonlat_about_pole_and_across_antimeridian(polar_gdf, mock_gdf):
    """
    Test that polygons in a projected CRS are converted to longitude and
    latitude whole: the cap closed round the pole, and the band cut at the
    antimeridian into parts either side of it. Polygons already in longitude
    and latitude are left as they are.
    """
    lonlat = _to_lonlat(polar_gdf)
    assert lonlat.crs.to_epsg() == 4326
    assert list(lonlat["Subregion"]) == ["Cap", "Band"]
    assert lonlat.is_valid.all()
    xmin, ymin, xmax, ymax = lonlat.total_bounds
    assert xmin >= -180.0 and xmax <= 180.0 and ymin >= -90.0

    cap, band = lonlat.geometry
    lons = np.arange(-179.5, 180.0, 1.0)
    assert all(cap.contains(Point(lon, -85.0)) for lon in lons)
    assert not any(cap.contains(Point(lon, -75.0)) for lon in lons)

    assert band.geom_type == "MultiPolygon"
    assert band.contains(Point(175.0, -75.0))
    assert band.contains(Point(-175.0, -75.0))
    assert not band.contains(Point(0.0, -75.0))
    assert not band.contains(Point(175.0, -70.0))

    assert _to_lonlat(mock_gdf).geometry.geom_equals(mock_gdf.geometry).all()


@patch("pyslfp.core.regions.ensure_data")
@patch("pyslfp.core.regions.gpd.read_file")
def test_projected_regions_agree_with_projection(
    mock_read_file, mock_ensure, region_engine, polar_gdf
):
    """
    Test that the regionmask regions of a dataset drawn in a projected CRS,
    held in longitude and latitude, mask the grid as the projection computed
    in that CRS does, up to points on the boundaries.
    """
    mock_read_file.return_value = polar_gdf
    regions = region_engine.imbie_ant_regions
    lons, lats = region_engine.lons()[:-1], region_engine.lats()
    masks = regions.mask_3D(lons, lats, drop=False)

    for name in ["Cap", "Band"]:
        projection = region_engine.imbie_ant_projection(name, value=0).data[:, :-1]
        mask = masks.sel(region=regions.map_keys(name)).values
        assert np.count_nonzero(mask != (projection == 1)) <= 2


@patch("pyslfp.core.regions.ensure_data")
@patch("pyslfp.core.regions.gpd.read_file")
def test_region_without_grid_points_warns(
    mock_read_file, mock_ensure, region_engine, polar_gdf
):
    """
    Test that a region too small to hold a grid point gives a warning and an
    empty mask, both for a dataset in longitude and latitude, masked by
    regionmask, and for one in a projected CRS.
    """
    # A box of a tenth of a degree, between the grid points at lmax=64.
    tiny = Polygon([(0.3, 0.3), (0.3, 0.4), (0.4, 0.4), (0.4, 0.3)])
    big = Polygon([(0, 0), (0, 10), (10, 10), (10, 0)])
    mock_read_file.return_value = gpd.GeoDataFrame(
        {"HYBAS_ID": ["101", "102"], "geometry": [big, tiny]}, crs="EPSG:4326"
    )
    with pytest.warns(UserWarning, match="contain no grid points"):
        proj = region_engine.hydrobasin_projection("102", value=0)
    assert np.all(proj.data == 0)

    to_polar = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)
    x, y = to_polar.transform(45.3, -75.3)
    polar_tiny = Polygon([(x, y), (x + 1000, y), (x + 1000, y + 1000), (x, y + 1000)])
    mock_read_file.return_value = gpd.GeoDataFrame(
        {"Subregion": ["Cap", "Tiny"], "geometry": [polar_gdf.geometry[0], polar_tiny]},
        crs="EPSG:3031",
    )
    with pytest.warns(UserWarning, match="contain no grid points"):
        proj = region_engine.imbie_ant_projection("Tiny", value=0)
    assert np.all(proj.data == 0)


def test_invalid_dataset_key(region_engine):
    """Test the internal error catch for bad dataset keys."""
    with pytest.raises(ValueError, match="must be 'ANT', 'GRL'"):
        region_engine._apply_regionmask("FAKE_KEY", "Region", 0.0)


# ==================================================================== #
#                  3. Composite Projections & Groupings                #
# ==================================================================== #


@patch.object(MockRegionHost, "list_imbie_ant_regions", return_value=["A", "B"])
@patch.object(MockRegionHost, "list_mouginot_grl_regions", return_value=["X", "Y"])
def test_ice_basin_groupings(mock_grl, mock_ant, region_engine):
    """Test that the grouping logic successfully organizes the names."""

    # Individual scheme
    individual = region_engine.ice_basin_groupings(scheme="individual")
    assert individual == [["ANT_A"], ["ANT_B"], ["GRL_X"], ["GRL_Y"]]

    # Ice sheets scheme
    sheets = region_engine.ice_basin_groupings(scheme="ice_sheets")
    assert sheets == [["ANT_A", "ANT_B"], ["GRL_X", "GRL_Y"]]

    # Unknown scheme
    with pytest.raises(ValueError, match="Unknown grouping scheme"):
        region_engine.ice_basin_groupings(scheme="fake_scheme")


@patch.object(MockRegionHost, "ice_basin_groupings")
@patch.object(MockRegionHost, "imbie_ant_projection")
@patch.object(MockRegionHost, "mouginot_grl_projection")
def test_grouped_ice_projections(
    mock_grl_proj, mock_ant_proj, mock_groupings, region_engine
):
    """Test that group projections correctly sum underlying mask grids."""

    # Mock the groupings to return one group with two regions
    mock_groupings.return_value = [["ANT_A", "GRL_X"]]

    # Create two fake SHGrids to act as the individual projections
    grid1 = region_engine.zero_grid()
    grid1.data[0, 0] = 1.0  # Mark a single pixel
    mock_ant_proj.return_value = grid1

    grid2 = region_engine.zero_grid()
    grid2.data[1, 1] = 1.0  # Mark a different pixel
    mock_grl_proj.return_value = grid2

    # Execute the grouping
    masks, labels = region_engine.grouped_ice_projections(groupings="dummy_scheme")

    assert labels == ["ANT_A + GRL_X"]
    assert len(masks) == 1

    # The combined mask should have both pixels marked
    combined_grid = masks[0]
    assert combined_grid.data[0, 0] == 1.0
    assert combined_grid.data[1, 1] == 1.0
    assert np.sum(combined_grid.data) == 2.0


# ==================================================================== #
#                  4. Composite & Universal Routing                    #
# ==================================================================== #


@pytest.mark.slow
def test_ar6_composite_projection(region_engine):
    """Test passing a list of AR6 regions creates a unified mask without double-counting."""
    # Get the individual masks
    grl_proj = region_engine.regionmask_projection("Greenland/Iceland", value=0)
    wais_proj = region_engine.regionmask_projection("W.Antarctica", value=0)

    # Get the composite mask from the list of regions
    composite_proj = region_engine.regionmask_projection(
        ["Greenland/Iceland", "W.Antarctica"], value=0
    )

    # The composite should exactly equal the logical OR of the individual masks
    expected_data = np.where((grl_proj.data == 1) | (wais_proj.data == 1), 1.0, 0.0)

    np.testing.assert_array_equal(composite_proj.data, expected_data)
    assert (
        np.max(composite_proj.data) == 1.0
    )  # Ensures no values of 2.0 (double counting)


@patch("pyslfp.core.regions.ensure_data")
@patch("pyslfp.core.regions.gpd.read_file")
def test_shapefile_composite_routing(
    mock_read_file, mock_ensure, region_engine, polar_gdf
):
    """Test that _apply_regionmask handles a list of regions via np.any()."""
    mock_read_file.return_value = polar_gdf

    # Test passing a list to the mocked IMBIE dataset
    proj = region_engine.imbie_ant_projection(["Cap", "Band"], value=0)
    cap = region_engine.imbie_ant_projection("Cap", value=0)
    band = region_engine.imbie_ant_projection("Band", value=0)

    assert isinstance(proj, SHGrid)
    assert np.all((proj.data == 0) | (proj.data == 1))
    # Ensure it actually accumulated both regions
    assert np.array_equal(proj.data, np.maximum(cap.data, band.data))
    assert np.sum(proj.data) > max(np.sum(cap.data), np.sum(band.data))


@pytest.mark.slow
def test_get_projection_integration(region_engine):
    """
    Test the universal router using built-in datasets (AR6 and the
    landlocked depressions) to verify it searches multiple datasets
    sequentially.
    """
    # Cross-dataset composite: the Caspian (landlocked) + W.Antarctica (AR6)
    composite = region_engine.get_projection(["Caspian Sea", "W.Antarctica"], value=0.0)

    # Verify it's a valid binary grid
    assert isinstance(composite, SHGrid)
    assert np.all((composite.data == 0) | (composite.data == 1))
    assert np.sum(composite.data) > 0

    # Ensure it fails cleanly if ANY region in the list is missing
    with pytest.raises(ValueError, match="Universal lookup failed: Region 'Atlantis'"):
        region_engine.get_projection(["Caspian Sea", "Atlantis"])


@patch.object(MockRegionHost, "iho_sea_projection")
@patch.object(MockRegionHost, "hydrobasin_projection")
def test_get_projection_mocked_routing(mock_hydro, mock_iho, region_engine):
    """
    Test the universal router against mocked shapefile loaders to ensure
    it accumulates data from different methods correctly.
    """
    # Setup mocks to return empty grids with one specific pixel set to 1
    grid_iho = region_engine.zero_grid()
    grid_iho.data[0, 0] = 1.0

    grid_hydro = region_engine.zero_grid()
    grid_hydro.data[1, 1] = 1.0

    # Configure the mocks to succeed only for specific names
    def iho_side_effect(name, value=np.nan):
        if name == "Gulf of Mexico":
            return grid_iho
        raise ValueError

    mock_iho.side_effect = iho_side_effect

    def hydro_side_effect(name, value=np.nan):
        if name == "Amazon":
            return grid_hydro
        raise ValueError

    mock_hydro.side_effect = hydro_side_effect

    # Perform the universal lookup
    composite = region_engine.get_projection(["Gulf of Mexico", "Amazon"], value=0.0)

    # Verify both pixels were accumulated into the final mask
    assert composite.data[0, 0] == 1.0  # Proves IHO was queried and accumulated
    assert composite.data[1, 1] == 1.0  # Proves Hydro was queried and accumulated
    assert np.max(composite.data) == 1.0


# ==================================================================== #
#                  5. Slow Integration Tests (Real Data)               #
# ==================================================================== #


@pytest.mark.slow
def test_real_imbie_ant_projection(region_engine):
    """Test real data loading and projection for IMBIE Antarctica."""
    names = region_engine.list_imbie_ant_regions()
    assert len(names) > 0

    # "G-H" is the Amundsen Sea Embayment
    assert "G-H" in names
    proj = region_engine.imbie_ant_projection("G-H", value=0.0)
    assert np.max(proj.data) == 1.0


@pytest.mark.slow
def test_real_imbie_ant_basins_near_pole(region_engine):
    """
    Test the IMBIE basins about the South Pole: no grid point lies in two of
    them, the pole lies in Jpp-K, and E-Ep, which crosses the antimeridian,
    covers 180 degrees but not 0 degrees at 86S.
    """
    masks = {
        name: region_engine.imbie_ant_projection(name, value=0.0).data == 1.0
        for name in region_engine.list_imbie_ant_regions()
    }
    assert np.max(sum(mask.astype(int) for mask in masks.values())) == 1

    # The final row of the extended grid is the South Pole.
    assert region_engine.lats()[-1] == -90.0
    assert np.all(masks["Jpp-K"][-1])

    lats, lons = region_engine.lats(), region_engine.lons()
    i = np.argmin(np.abs(lats + 86.0))
    assert masks["E-Ep"][i, np.argmin(np.abs(lons - 180.0))]
    assert not masks["E-Ep"][i, 0]


@pytest.mark.slow
def test_real_basin_regions_agree_with_projection(region_engine):
    """
    Test that the regionmask regions of the IMBIE and Greenland basins, held
    in longitude and latitude, mask the grid as the projections computed in
    polar stereographic coordinates do, up to points on the boundaries.
    """
    lons, lats = region_engine.lons()[:-1], region_engine.lats()
    for regions, projection in [
        (region_engine.imbie_ant_regions, region_engine.imbie_ant_projection),
        (region_engine.mouginot_grl_regions, region_engine.mouginot_grl_projection),
    ]:
        assert all(polygon.is_valid for polygon in regions.polygons)
        masks = regions.mask_3D(lons, lats, drop=False)
        for name in regions.names:
            expected = projection(name, value=0.0).data[:, :-1] == 1.0
            mask = masks.sel(region=regions.map_keys(name)).values
            assert np.count_nonzero(mask != expected) <= 2, name


@pytest.mark.slow
def test_real_mouginot_grl_projection(region_engine):
    """Test real data loading and projection for Mouginot Greenland."""
    names = region_engine.list_mouginot_grl_regions()
    assert len(names) > 0

    # "NW" is the North-West basin
    assert "NW" in names
    proj = region_engine.mouginot_grl_projection("NW", value=0.0)
    assert np.max(proj.data) == 1.0


@pytest.mark.slow
def test_real_hydrobasin_projection(region_engine):
    """Test real data loading and projection for HydroBASINS."""
    names = region_engine.list_hydrobasins()
    assert len(names) > 0

    # "4030025450" is the Ganges-Brahmaputra-Meghna basin
    assert "4030025450" in names
    proj = region_engine.hydrobasin_projection("4030025450", value=0.0)
    assert np.max(proj.data) == 1.0


@pytest.mark.slow
def test_real_iho_seas_projection(region_engine):
    """Test real data loading and projection for IHO Seas."""
    names = region_engine.list_iho_seas()
    assert len(names) > 0

    assert "Gulf of Mexico" in names
    proj = region_engine.iho_sea_projection("Gulf of Mexico", value=0.0)
    assert np.max(proj.data) == 1.0


@pytest.mark.slow
def test_real_get_projection_composite(region_engine):
    """
    Test the universal router across multiple REAL datasets.
    This is the ultimate end-to-end integration test for the module.
    """
    # This will trigger the loading of AR6, IHO, and Mouginot
    proj = region_engine.get_projection(
        ["W.Antarctica", "Gulf of Mexico", "NW"], value=0.0
    )

    assert isinstance(proj, SHGrid)
    assert np.all((proj.data == 0.0) | (proj.data == 1.0))
    assert np.sum(proj.data) > 0


# ==================================================================== #
#                  6. Plotting & Universal Listing                     #
# ==================================================================== #


@patch("pyslfp.core.regions.ensure_data")
@patch("pyslfp.core.regions.gpd.read_file")
def test_list_all_regions(mock_read_file, mock_ensure, region_engine, mock_gdf):
    """Test that the master dictionary returns the expected structure."""
    # Return the raw mock for HydroBASINS (which doesn't use .to_crs())
    mock_read_file.return_value = mock_gdf

    # Prevent regionmask from trying to load Natural Earth internally
    dummy_ne = MagicMock()
    dummy_ne.names = ["Mocked Ocean Basin"]
    region_engine._ne_ocean_regions = dummy_ne

    # Patch the GeoDataFrame methods so they gracefully return the mock_gdf
    # for the other loaders (IMBIE, Mouginot, etc.)
    with (
        patch.object(gpd.GeoDataFrame, "to_crs", return_value=mock_gdf),
        patch.object(gpd.GeoDataFrame, "dissolve", return_value=mock_gdf),
        patch.object(gpd.GeoDataFrame, "reset_index", return_value=mock_gdf),
    ):
        all_regions = region_engine.list_all_regions()

    assert isinstance(all_regions, dict)
    assert "AR6 (IPCC Climate Regions)" in all_regions
    assert "IMBIE (Antarctica)" in all_regions
    assert "HydroBASINS (Level 3)" in all_regions
    assert "Natural Earth (Oceans)" in all_regions

    # Check that our mocked regions populated the lists
    assert "AntA" in all_regions["IMBIE (Antarctica)"]
    assert "GrlA" in all_regions["Mouginot (Greenland)"]
    assert "101" in all_regions["HydroBASINS (Level 3)"]
    assert "Mocked Ocean Basin" in all_regions["Natural Earth (Oceans)"]
    assert "GlacA" in all_regions["GTN-G (Glacier Regions)"]


def test_boundaries_plotted_in_crs_of_basins(region_engine, polar_gdf, mock_gdf):
    """
    Test that boundaries are handed to cartopy in the CRS of their
    GeoDataFrame: polar stereographic for basins drawn in it, and longitude
    and latitude otherwise.
    """
    ax = MagicMock()
    region_engine._plot_gdf_boundaries(ax, polar_gdf, "Subregion", None)
    crs = ax.add_geometries.call_args.kwargs["crs"]
    assert isinstance(crs, ccrs.Projection)
    assert crs.to_epsg() == 3031

    ax.reset_mock()
    region_engine._plot_gdf_boundaries(ax, mock_gdf, "Subregion", ["AntA"])
    assert isinstance(ax.add_geometries.call_args.kwargs["crs"], ccrs.PlateCarree)


@pytest.mark.slow
@patch.object(regionmask.Regions, "plot")
def test_ar6_and_ne_ocean_plotters(mock_rm_plot, region_engine):
    """Test that the built in regionmask plotters can handle string filtering without crashing."""

    region_engine.plot_ar6_boundaries(None, region_names="W.Antarctica")
    mock_rm_plot.assert_called_once()
    mock_rm_plot.reset_mock()

    # Dynamically pull available ocean names to prevent version-specific KeyErrors
    oceans = region_engine.list_ne_oceans()

    region_engine.plot_ne_ocean_boundaries(None, region_names=[oceans[0], oceans[1]])
    mock_rm_plot.assert_called_once()


@pytest.mark.slow
@patch.object(MockRegionHost, "plot_ar6_boundaries")
@patch.object(MockRegionHost, "plot_iho_sea_boundaries")
def test_universal_plot_routing(mock_plot_iho, mock_plot_ar6, region_engine):
    """Test that plot_boundaries correctly routes requests to dataset specific plotters."""

    # Route an AR6 region and an IHO region
    region_engine.plot_boundaries(None, ["W.Antarctica", "Gulf of Mexico"])

    # Assert that the specific plotters were called exactly once with the correctly grouped lists
    mock_plot_ar6.assert_called_once_with(None, region_names=["W.Antarctica"])
    mock_plot_iho.assert_called_once_with(None, region_names=["Gulf of Mexico"])

    # Test failure on unknown region
    with pytest.raises(ValueError, match="Universal plot failed"):
        region_engine.plot_boundaries(None, ["FakeRegion"])

    # Test warning for Caspian Sea (has no vector boundaries)
    with pytest.warns(UserWarning, match="has no boundaries to plot"):
        region_engine.plot_boundaries(None, ["Caspian Sea"])

    # GTN-G glacier regions route to their own plotter
    with patch.object(MockRegionHost, "plot_gtng_boundaries") as mock_plot_gtng:
        region_engine.plot_boundaries(None, ["Svalbard and Jan Mayen"])
    mock_plot_gtng.assert_called_once_with(
        None, region_names=["Svalbard and Jan Mayen"]
    )
