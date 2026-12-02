"""Calculating the UVWs for a measurement set towards a direction"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import astropy.units as u
import numpy as np
from astropy.constants import c as speed_of_light
from astropy.coordinates import GCRS, ICRS, EarthLocation, SkyCoord
from astropy.time import Time
from casacore.tables import table, taql
from numpy.typing import NDArray
from tqdm import tqdm

from jolly_roger.baselines import (
    BaselineData,
    Baselines,
    OpenMSTables,
    get_baselines_from_ms,
    get_baselines_from_tables,
    get_open_ms_tables,
)
from jolly_roger.hour_angles import (
    PositionHourAngles,
    make_hour_angles_for_ms,
    make_hour_angles_from_tables,
)
from jolly_roger.logging import logger


def ensure_object_name_list(
    object_name: str | SkyCoord | Sequence[str | SkyCoord],
) -> list[str | SkyCoord]:
    """Normalise a single object name/position, or a collection of them, into a list.

    Args:
        object_name (str | SkyCoord | Sequence[str  |  SkyCoord]): A single object, or a collection of objects

    Returns:
        list[str | SkyCoord]: The objects as a list
    """
    object_name = (
        [object_name] if isinstance(object_name, str | SkyCoord) else list(object_name)
    )
    assert isinstance(object_name, list), (
        f"Expected type list, got {type(object_name)=}"
    )

    return object_name


def object_name_to_str(object_name: str | SkyCoord) -> str:
    """Render an object name/position as a display string, for use in
    ``WDelays``/``WDelayRates`` and anywhere else a plain string is required
    (plot labels, filenames, log messages).

    Args:
        object_name (str | SkyCoord): The object name, or its sky position

    Returns:
        str: The object name, or a sexagesimal rendering of its position
    """
    return (
        object_name
        if isinstance(object_name, str)
        else cast(str, object_name.to_string("hmsdms", precision=1))
    )


@dataclass(frozen=True)
class WDelays:
    """Representation and mappings for the w-coordinate derived delays"""

    object_name: str
    """The name of the object that the delays are derived towards"""
    w_delays: u.Quantity
    """The w-derived delay. Shape is [baseline, time]"""
    b_map: dict[tuple[int, int], int]
    """The mapping between (ANTENNA1,ANTENNA2) to baseline index"""
    time_map: dict[float, int]
    """The mapping between time (MJDs from measurement set) to index"""
    elevation: u.Quantity
    """The elevation of the target object in time order of steps in the MS"""
    guard_region: u.Quantity | None = None
    """Define a guard region around the delay=0 based on a nominal field of view. Will be of shape {baseline, timestep}"""
    w_rates: u.Quantity | None = None
    """The time derivative of the w-derived delay (a dimensionless delay-rate). Multiplied by frequency this is the fringe-rate. Shape is [baseline, time]. If None it is derived from ``w_delays`` via ``get_w_rates``"""
    rate_guard_region: u.Quantity | None = None
    """Define a guard region around delay-rate=0 based on a nominal field of view, as a dimensionless delay-rate. Will be of shape {baseline, timestep}"""
    object_radius: u.Quantity = 0 * u.deg
    """The angular radius of the object, modelled as a disc"""
    object_extent: u.Quantity | None = None
    """Half-width in delay of the object's disc about ``w_delays``. Will be of shape {baseline, timestep}. None for a point."""
    object_rate_extent: u.Quantity | None = None
    """Half-width in delay-rate of the object's disc about ``w_rates``, dimensionless. Will be of shape {baseline, timestep}. None for a point."""


def _time_map_to_seconds(time_map: dict[Any, int]) -> NDArray[np.floating[Any]]:
    """Order the keys of a time map by their index, returned in seconds"""
    ordered = sorted(time_map.items(), key=lambda item: item[1])
    return np.array(
        [
            key.to_value(u.s) if isinstance(key, u.Quantity) else float(key)
            for key, _ in ordered
        ]
    )


def _gradient_in_time(
    values: NDArray[np.floating[Any]], time_s: NDArray[np.floating[Any]]
) -> NDArray[np.floating[Any]]:
    """Derivative along the last (time) axis. Fewer than two timesteps have no rate.

    The times need not be in order (e.g. the 'first seen' order of a time map, where
    TIME_CENTROID differs between baselines), so the derivative is taken in time
    order and returned in the order given."""
    if len(time_s) < 2:
        return np.zeros_like(values)
    order = np.argsort(time_s, kind="stable")
    gradient = np.empty_like(values, dtype=float)
    gradient[..., order] = np.gradient(values[..., order], time_s[order], axis=-1)
    return gradient


def get_w_rates(w_delays: WDelays) -> u.Quantity:
    """Return the delay-rate of the object described by ``w_delays``. Should
    ``w_rates`` not be attached it is derived from ``w_delays`` and the ``time_map``.

    Args:
        w_delays (WDelays): The object delays

    Returns:
        u.Quantity: The dimensionless delay-rate, of shape [baseline, time]
    """
    if w_delays.w_rates is not None:
        return w_delays.w_rates

    time_s = _time_map_to_seconds(w_delays.time_map)
    rates = _gradient_in_time(w_delays.w_delays.to(u.s).value, time_s)
    return rates * u.dimensionless_unscaled


def default_object_radius(
    object_name: str | SkyCoord,
    sun: u.Quantity = 0.5 * u.deg,
    moon: u.Quantity = 0.27 * u.deg,
) -> u.Quantity:
    """The angular radius of an object when none is given: the radio Sun
    (including the quiet-Sun corona near 1 GHz), the Moon, or a point for
    anything else

    Args:
        object_name (str | SkyCoord): The object name, or its sky position
        sun (u.Quantity, optional): Radius of the Sun. Defaults to 0.5 deg.
        moon (u.Quantity, optional): Radius of the Moon. Defaults to 0.27 deg.

    Returns:
        u.Quantity: The radius
    """
    if isinstance(object_name, str) and object_name.lower() == "sun":
        return sun
    if isinstance(object_name, str) and object_name.lower() == "moon":
        return moon
    return 0 * u.deg


def projected_extent(uvws: u.Quantity, radius: u.Quantity) -> u.Quantity:
    """Half-width in delay of a disc of angular ``radius`` about the direction
    the ``uvws`` are computed toward:

    >>> radius * np.hypot(u, v) / speed_of_light

    Args:
        uvws (u.Quantity): The UVW coordinates, in metres, shape (3, baseline, time)
        radius (u.Quantity): The angular radius

    Returns:
        u.Quantity: The half-width in delay for (baseline, timestep)
    """
    uvws_m = uvws.to("m").value
    extent_s = (
        radius.to("rad").value
        * np.hypot(uvws_m[0], uvws_m[1])
        / speed_of_light.to("m/s").value
    )
    return extent_s * u.s


def object_half_width_s(
    w_delays: WDelays,
    baseline_idx: NDArray[np.int_] | slice,
    time_idx: NDArray[np.int_] | slice,
    beam_delay_s: float = 0.0,
) -> NDArray[np.floating[Any]]:
    """Half-width of an object in delay: its disc's extent plus ``beam_delay_s``,
    the spread of an object seen through the frequency-dependent primary beam
    (D / c)

    Args:
        w_delays (WDelays): The object's delays and extent
        baseline_idx (NDArray[np.int_] | slice): Baseline index of each value
        time_idx (NDArray[np.int_] | slice): Time index of each value
        beam_delay_s (float, optional): Spread from the primary beam, in seconds. Defaults to 0.0.

    Returns:
        NDArray[np.floating[Any]]: The half-width, in seconds
    """
    delays_s = w_delays.w_delays[baseline_idx, time_idx].to("s").value
    if w_delays.object_extent is None:
        return np.full_like(delays_s, beam_delay_s, dtype=float)
    return beam_delay_s + w_delays.object_extent[baseline_idx, time_idx].to("s").value


def projected_rate_extent(
    uvws: u.Quantity, time_s: NDArray[np.floating[Any]], radius: u.Quantity
) -> u.Quantity:
    """Half-width in delay-rate of a disc of angular ``radius`` about the
    direction the ``uvws`` are computed toward, the delay-rate counterpart to
    ``projected_extent``:

    >>> radius * np.hypot(du/dt, dv/dt) / speed_of_light

    Args:
        uvws (u.Quantity): The UVW coordinates, in metres, shape (3, baseline, time)
        time_s (NDArray[np.floating[Any]]): The time of each timestep, in seconds
        radius (u.Quantity): The angular radius

    Returns:
        u.Quantity: The dimensionless half-width for (baseline, timestep)
    """
    uv_rates_m_s = _gradient_in_time(uvws.to("m").value[:2], np.asarray(time_s))
    rate_extent = (
        radius.to("rad").value
        * np.hypot(uv_rates_m_s[0], uv_rates_m_s[1])
        / speed_of_light.to("m/s").value
    )
    return rate_extent * u.dimensionless_unscaled


def construct_rate_guard_region(
    uvws: u.Quantity, time_s: NDArray[np.floating[Any]], radial_fov: u.Quantity
) -> u.Quantity:
    """Construct the expected region around delay-rate=0 occupied by the field. This
    is the delay-rate counterpart to ``construct_guard_region``. Implements:

    >>> theta * np.hypot(du/dt, dv/dt) / speed_of_light

    which bounds the delay-rate of a source offset by ``theta`` from the phase
    direction. Multiply by frequency to obtain the fringe-rate.

    Args:
        uvws (u.Quantity): The UVW coordinates, in meters, towards the phase direction
        time_s (NDArray[np.floating[Any]]): The time of each timestep, in seconds
        radial_fov (u.Quantity): The radial field of view to protect, in radians

    Returns:
        u.Quantity: The dimensionless rate guard region for (baseline, timestep), matching the ordering of the ``uvws``
    """
    assert uvws.ndim == 3, f"Expected a rank 3 array, got {uvws.shape=}"
    assert uvws.shape[0] == 3, (
        f"Expected first axies to be (u,v,w), got something else, {uvws.shape=}"
    )
    assert uvws.shape[-1] == len(time_s), (
        f"Mismatch between {uvws.shape=} and {len(time_s)=}"
    )

    logger.info(
        f"Constructing guard region around delay-rate=0 using {radial_fov.to('deg')}"
    )

    return projected_rate_extent(uvws=uvws, time_s=time_s, radius=radial_fov)


def construct_guard_region(uvws: u.Quantity, radial_fov: u.Quantity) -> u.Quantity:
    """Construct the expected region around delay=0 to protect the field
    data from being contaminated by objects to be nulled. Implements:

    >>> theta * np.hypot(u, v) / speed_of_light

    where theta is the nominal field of view

    Args:
        uvws (u.Quantity): The UVW coordinates, in meters, towards the phase direction
        radial_fov (u.Quantity): The radial field of view to protect, in radians

    Returns:
        u.Quantity: The guard region for (baseline, timestep), matching the oordering of the ``uvws``
    """

    assert uvws.ndim == 3, f"Expected a rank 3 array, got {uvws.shape=}"
    assert uvws.shape[0] == 3, (
        f"Expected first axies to be (u,v,w), got something else, {uvws.shape=}"
    )

    logger.info(
        f"Constructing guard region around delay=0 using {radial_fov.to('deg')}"
    )

    fov = projected_extent(uvws=uvws, radius=radial_fov)

    assert fov.ndim == 2, f"Unexpected {fov.shape=}"
    assert fov.shape == uvws.shape[1:], (
        f"Mismatch in expected dimensions {fov.shape=} to {uvws.shape[1:]=}"
    )

    return fov


def get_object_delay_from_tables(
    open_ms_tables: OpenMSTables,
    phase_dir: SkyCoord,
    object_name: str | SkyCoord | Sequence[str | SkyCoord] = "sun",
    reverse_baselines: bool = False,
    flip_uvw_sign: bool = False,
    phase_dir_tolerance_m: float = 0.1,
    radial_fov: u.Quantity | None = None,
    object_radii: Sequence[u.Quantity] | None = None,
) -> list[WDelays]:
    """Calculate the object delay from already-open MS tables, so a caller
    that already holds ``open_ms_tables`` need not re-open the MS.

    Args:
        open_ms_tables (OpenMSTables): Already-open references to the MS tables
        phase_dir (SkyCoord): The phase direction (this couuls be more broadly considered direction 1)
        object_name (str | SkyCoord | Sequence[str  |  SkyCoord], optional): The collection of other sky positions to calculate the delays towards. Defaults to "sun".
        reverse_baselines (bool, optional): Whether the MS has antennas recorded as (ant1, ant2) or (ant2, ant1), where ant2 is always larger. Defaults to False.
        flip_uvw_sign (bool, optional): Indicates whether a sign slip needs to be introduced to the UVWs. Defaults to False.
        phase_dir_tolerance_m (float, optional): The largest difference, in metres, allowed between UVWs computed toward the phase direction and the UVW column. Defaults to 0.1.
        radial_fov (u.Quantity, optional): The radial angular size of the guard region of the main lobe that will be guarded in delay space. If None no guard boundaries are attached to the returned ``WDelays``.
        object_radii (Sequence[u.Quantity] | None, optional): Angular radius of each object, in the order of ``object_name``. If None each takes ``default_object_radius``. Defaults to None.

    Returns:
        list[WDelays]: Description of the delay towards the nominated object. A list of objects will always be returned.
    """
    object_name_list = ensure_object_name_list(object_name)
    _check_object_radii(object_name_list, object_radii)

    baselines = get_baselines_from_tables(
        open_ms_tables=open_ms_tables,
        reverse_baselines=reverse_baselines,
    )
    hour_angles_phase = make_hour_angles_from_tables(
        open_ms_tables=open_ms_tables,
        position=phase_dir,
    )
    object_hour_angles = [
        (
            name,
            make_hour_angles_from_tables(open_ms_tables=open_ms_tables, position=name),
        )
        for name in object_name_list
    ]
    uvws_phase = xyz_to_uvw(
        baselines=baselines, hour_angles=hour_angles_phase, flip_uvw_sign=flip_uvw_sign
    )
    check_phase_dir(
        open_ms_tables=open_ms_tables,
        uvws_phase=uvws_phase,
        tolerance_m=phase_dir_tolerance_m,
    )

    return get_object_delay(
        baselines=baselines,
        hour_angles_phase=hour_angles_phase,
        object_hour_angles=object_hour_angles,
        flip_uvw_sign=flip_uvw_sign,
        radial_fov=radial_fov,
        uvws_phase=uvws_phase,
        object_radii=object_radii,
    )


def _check_object_radii(
    object_names: Sequence[str | SkyCoord],
    object_radii: Sequence[u.Quantity] | None,
) -> None:
    if object_radii is not None and len(object_radii) != len(object_names):
        msg = (
            f"Got {len(object_radii)} object radii for {len(object_names)} objects "
            f"({', '.join(object_name_to_str(name) for name in object_names)}); "
            "give one radius per object, in the same order"
        )
        raise ValueError(msg)


class PhaseDirMismatchError(ValueError):
    pass


def check_phase_dir(
    open_ms_tables: OpenMSTables,
    uvws_phase: UVWs,
    tolerance_m: float = 0.1,
    sample_rows: int = 1000,
) -> None:
    """Check that the UVWs computed toward the phase direction reproduce the
    measurement set's UVW column, so that the delays predicted from it are those
    of the data. Skipped, with a warning, if the sampled UVWs are all zero.

    Args:
        open_ms_tables (OpenMSTables): The open measurement set
        uvws_phase (UVWs): UVWs computed toward the phase direction
        tolerance_m (float, optional): The largest difference allowed, in metres. Defaults to 0.1.
        sample_rows (int, optional): The number of rows compared, from the start. Defaults to 1000.

    Raises:
        PhaseDirMismatchError: If the UVWs differ by more than ``tolerance_m``
    """
    main_table = open_ms_tables.main_table
    n_rows = min(sample_rows, main_table.nrows())
    ant_1 = main_table.getcol("ANTENNA1", 0, n_rows)
    ant_2 = main_table.getcol("ANTENNA2", 0, n_rows)
    uvw = main_table.getcol("UVW", 0, n_rows)
    times = main_table.getcol("TIME_CENTROID", 0, n_rows)
    b_map = uvws_phase.baselines.b_map
    time_map = uvws_phase.hour_angles.time_map
    rows = [
        i
        for i in range(n_rows)
        if ant_1[i] != ant_2[i] and (int(ant_1[i]), int(ant_2[i])) in b_map
    ]
    if not rows or not np.any(uvw[rows]):
        logger.warning("The UVW column is empty, so the phase direction is not checked")
        return

    baseline_idx = [b_map[(int(ant_1[i]), int(ant_2[i]))] for i in rows]
    time_idx = [time_map[times[i] * u.s] for i in rows]
    computed = uvws_phase.uvws.to(u.m).value[:, baseline_idx, time_idx].T
    difference = float(np.abs(computed - uvw[rows]).max())
    if difference > tolerance_m:
        msg = (
            f"UVWs computed toward the phase direction "
            f"{open_ms_tables.phase_dir.to_string('hmsdms')} differ from the UVW "
            f"column by up to {difference:.3g} m. The FIELD table may not give the "
            "phase centre of the data, as in ASKAP measurement sets that have not "
            "been through fix_ms_dir (fixms), so predicted delays would be wrong. "
            "If the UVW convention differs slightly, as for some telescopes, raise "
            "the tolerance with --phase-dir-tolerance-m."
        )
        raise PhaseDirMismatchError(msg)
    logger.info(f"Phase direction matches the UVW column to {difference:.2g} m")


def get_object_delay_for_ms(
    ms_path: Path,
    phase_dir: SkyCoord,
    object_name: str | SkyCoord | Sequence[str | SkyCoord] = "sun",
    reverse_baselines: bool = False,
    flip_uvw_sign: bool = False,
    radial_fov: u.Quantity | None = None,
    object_radii: Sequence[u.Quantity] | None = None,
) -> list[WDelays]:
    """Calculate the delay between the phase-direction in the measuurement and a set of object directions.
    The delay is calculated by computing the UVWs in both directions and examining the difference in the
    w-term.

    Args:
        ms_path (Path): The measurement set and associated meta-data
        phase_dir (SkyCoord): The phase direction (this couuls be more broadly considered direction 1)
        object_name (str | SkyCoord | Sequence[str  |  SkyCoord], optional): The collection of other sky positions to calculate the delays towards. Defaults to "sun".
        reverse_baselines (bool, optional): Whether the MS has antennas recorded as (ant1, ant2) or (ant2, ant1), where ant2 is always larger. Defaults to False.
        flip_uvw_sign (bool, optional): Indicates whether a sign slip needs to be introduced to the UVWs. Defaults to False.
        radial_fov (u.Quantity, optional): The radial angular size of the guard region of the main lobe that will be guarded in delay space. If None no guard boundaries are attached to the returned ``WDelays``.
        object_radii (Sequence[u.Quantity] | None, optional): Angular radius of each object, in the order of ``object_name``. If None each takes ``default_object_radius``. Defaults to None.

    Returns:
        list[WDelays]: Description of the delay towards the nominated object. A list of objects will always be returned.
    """
    with get_open_ms_tables(ms_path) as open_ms_tables:
        return get_object_delay_from_tables(
            open_ms_tables=open_ms_tables,
            phase_dir=phase_dir,
            object_name=object_name,
            reverse_baselines=reverse_baselines,
            flip_uvw_sign=flip_uvw_sign,
            radial_fov=radial_fov,
            object_radii=object_radii,
        )


def get_object_delay(
    baselines: Baselines,
    hour_angles_phase: PositionHourAngles,
    object_hour_angles: Sequence[tuple[str | SkyCoord, PositionHourAngles]],
    flip_uvw_sign: bool = False,
    radial_fov: u.Quantity | None = None,
    uvws_phase: UVWs | None = None,
    object_radii: Sequence[u.Quantity] | None = None,
) -> list[WDelays]:
    """Compute the w-derived delays between the phase direction and each object.

    Args:
        baselines (Baselines): The baseline vectors
        hour_angles_phase (PositionHourAngles): Hour angles towards the phase direction
        object_hour_angles (Sequence[tuple[str | SkyCoord, PositionHourAngles]]): The (name, hour angles) for each object
        flip_uvw_sign (bool, optional): Flip the sign of the UVWs. Defaults to False.
        radial_fov (u.Quantity | None, optional): Radial FoV for the guard region. Defaults to None.
        uvws_phase (UVWs | None, optional): UVWs toward the phase direction, if already computed. Defaults to None.
        object_radii (Sequence[u.Quantity] | None, optional): Angular radius of each object, in the order of ``object_hour_angles``. If None each takes ``default_object_radius``. Defaults to None.

    Returns:
        list[WDelays]: The delay towards each nominated object
    """
    if uvws_phase is None:
        uvws_phase = xyz_to_uvw(
            baselines=baselines,
            hour_angles=hour_angles_phase,
            flip_uvw_sign=flip_uvw_sign,
        )

    time_s = u.Quantity(hour_angles_phase.time_mjds, u.s).value

    guard_region: None | u.Quantity = None
    rate_guard_region: None | u.Quantity = None
    if radial_fov is not None:
        guard_region = construct_guard_region(
            uvws=uvws_phase.uvws, radial_fov=radial_fov
        )
        rate_guard_region = construct_rate_guard_region(
            uvws=uvws_phase.uvws, time_s=time_s, radial_fov=radial_fov
        )

    _check_object_radii([name for name, _ in object_hour_angles], object_radii)
    object_w_delays: list[WDelays] = []

    for index, (object_name, hour_angles_object) in enumerate(object_hour_angles):
        uvws_object = xyz_to_uvw(
            baselines=baselines,
            hour_angles=hour_angles_object,
            flip_uvw_sign=flip_uvw_sign,
        )

        # Subtract the w-coordinates out. Since these uvws have
        # been computed towards different directions the difference
        # in w-coordinate is the delay distance
        w_diffs = uvws_object.uvws[2] - uvws_phase.uvws[2]

        delay_for_object = (w_diffs / speed_of_light).decompose()
        rate_for_object = (
            _gradient_in_time(delay_for_object.to(u.s).value, time_s)
            * u.dimensionless_unscaled
        )

        if object_radii is None:
            radius = default_object_radius(object_name)
            source = "built-in" if radius > 0 else "a point, as none was given"
        else:
            radius = object_radii[index]
            source = "given"
        logger.info(
            f"Radius of {object_name_to_str(object_name)}: {radius.to('deg'):.3g} ({source})"
        )
        object_extent = object_rate_extent = None
        if radius > 0:
            object_extent = projected_extent(uvws=uvws_object.uvws, radius=radius)
            object_rate_extent = projected_rate_extent(
                uvws=uvws_object.uvws, time_s=time_s, radius=radius
            )

        w_delay = WDelays(
            object_name=object_name_to_str(object_name),
            w_delays=delay_for_object,
            b_map=baselines.b_map,
            time_map=hour_angles_phase.time_map,
            elevation=hour_angles_object.elevation,
            guard_region=guard_region,
            w_rates=rate_for_object,
            rate_guard_region=rate_guard_region,
            object_radius=radius.to(u.deg),
            object_extent=object_extent,
            object_rate_extent=object_rate_extent,
        )
        logger.info(f"Have created for {w_delay.object_name}")
        object_w_delays.append(w_delay)

    return object_w_delays


@dataclass(frozen=True)
class WDelayRates:
    """Representation and mappings for the w-coordinate derived delays"""

    object_name: str
    """The name of the object that the delays are derived towards"""
    w_delays: u.Quantity
    """The w-derived delay. Shape is [baseline, time]"""
    w_rates: u.Quantity
    """The w-derived rates. Shape is [baseline, time]"""
    b_map: dict[tuple[int, int], int]
    """The mapping between (ANTENNA1,ANTENNA2) to baseline index"""
    time_map: dict[float, int]
    """The mapping between time (MJDs from measurement set) to index"""
    elevation: u.Quantity
    """The elevation of the target object in time order of steps in the MS"""


def get_object_delayrate_for_baseline(
    baseline_data: BaselineData,
    object_name: str | SkyCoord | Sequence[str | SkyCoord] = "sun",
    reverse_baselines: bool = False,
) -> list[WDelayRates]:
    object_name_list = ensure_object_name_list(object_name)
    assert baseline_data.ms_path is not None, "baseline_data has no ms_path"
    ms_path = baseline_data.ms_path

    # Generate the two sets of uvw coordinate objects
    baselines = get_baselines_from_ms(
        ms_path=ms_path,
        reverse_baselines=reverse_baselines,
    )
    hour_angles_phase = make_hour_angles_for_ms(
        ms_path=ms_path,
        position=None,  # gets the position from phase direction
    )
    uvws_phase = xyz_to_uvw(baselines=baselines, hour_angles=hour_angles_phase)

    baseline_idx = baselines.b_map[(baseline_data.ant_1, baseline_data.ant_2)]

    object_w_delay_rates: list[WDelayRates] = []

    for _object_name in object_name_list:
        hour_angles_object = make_hour_angles_for_ms(
            ms_path=ms_path,
            position=_object_name,  # gets the position from phase direction
        )
        uvws_object = xyz_to_uvw(baselines=baselines, hour_angles=hour_angles_object)

        # Subtract the w-coordinates out. Since these uvws have
        # been computed towards different directions the difference
        # in w-coordinate is the delay distance
        w_diffs = (uvws_object.uvws[2] - uvws_phase.uvws[2])[baseline_idx]

        delay_for_object = (w_diffs / speed_of_light).decompose()

        mean_freq = baseline_data.freq_chan.mean().to(u.Hz)

        delay_rate_for_object = (
            np.gradient(delay_for_object, (hour_angles_object.time.jd * u.day).to(u.s))
            * mean_freq
        )  # s / s * Hz

        w_delay_rate = WDelayRates(
            object_name=object_name_to_str(_object_name),
            w_delays=delay_for_object,
            w_rates=delay_rate_for_object,
            b_map=baselines.b_map,
            time_map=hour_angles_phase.time_map,
            elevation=hour_angles_object.elevation,
        )
        logger.info(f"Have created for {w_delay_rate.object_name}")
        object_w_delay_rates.append(w_delay_rate)

    return object_w_delay_rates


@dataclass
class UVWs:
    """A small container to represent uvws"""

    uvws: np.ndarray
    """The (U,V,W) coordinatesm shape [coord, baseline, time]"""
    hour_angles: PositionHourAngles
    """The hour angle information used to construct the UVWs"""
    baselines: Baselines
    """The set of antenna baselines used for form the UVWs"""


def gcrs_antenna_positions(
    ant_xyz: u.Quantity | NDArray[np.floating[Any]], times: Time
) -> NDArray[np.floating[Any]]:
    """Rotate Earth-fixed (ITRF) antenna positions into the GCRS for each time. The GCRS
    axes are aligned with the ICRS (J2000), and the rotation accounts for precession,
    nutation, Earth rotation (UT1) and polar motion.

    Args:
        ant_xyz (u.Quantity | NDArray[np.floating[Any]]): Antenna ITRF (X,Y,Z) positions, in m, shape (ant, 3)
        times (Time): The times to evaluate the positions at

    Returns:
        NDArray[np.floating[Any]]: The GCRS antenna positions, in m. Shape is (3, ant, time)
    """
    ant_xyz_m = u.Quantity(ant_xyz, u.m).value
    antennas = EarthLocation.from_geocentric(*ant_xyz_m.T, unit=u.m)
    positions, _ = antennas[:, None].get_gcrs_posvel(np.atleast_1d(times)[None, :])
    return positions.xyz.to(u.m).value


def _icrs_aligned_ra_dec(
    position: SkyCoord,
) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]:
    """The right ascension and declination, in radians, of a direction in a frame whose
    axes are aligned with the ICRS. Geocentric (GCRS) positions, such as the Sun's, are
    used as they are. All other positions are transformed to the ICRS."""
    if not isinstance(position.frame, GCRS):
        position = position.transform_to(ICRS())
    return np.asarray(position.ra.rad), np.asarray(position.dec.rad)


def xyz_to_uvw(
    baselines: Baselines,
    hour_angles: PositionHourAngles,
    flip_uvw_sign: bool = False,
) -> UVWs:
    """Generate the UVWs for a given set of baselines towards a position across
    a series of times.

    The antenna positions are rotated into the GCRS at each time, and the
    baselines are projected onto the (u,v,w) axes of the direction in the ICRS
    (J2000) frame. This matches how the UVW column of a measurement set is
    defined (e.g. ASKAP), and includes precession, nutation, Earth rotation and
    polar motion. Aberration is not applied.

    Args:
        baselines (Baselines): The set of baselines vectors to use
        hour_angles (PositionHourAngles): The times and position to generate UVWs for
        flip_uvw_sign (bool, optional): Flip the UVWs (required for LOFAR). Defaults to False.

    Returns:
        UVWs: The generated set of UVWs
    """
    positions = gcrs_antenna_positions(
        ant_xyz=baselines.ant_xyz, times=hour_angles.time
    )

    # Baselines follow the convention of ``baselines.b_xyz``: ant[b_idx[:, 0]] - ant[b_idx[:, 1]]
    # b_gcrs shape: (3, baseline, time)
    b_gcrs = positions[:, baselines.b_idx[:, 0]] - positions[:, baselines.b_idx[:, 1]]

    ra, dec = _icrs_aligned_ra_dec(hour_angles.position)
    # The direction may move (e.g. the Sun), in which case there is a basis per time
    ra, dec = np.broadcast_arrays(ra, dec)
    sin_ra, cos_ra = np.sin(ra), np.cos(ra)
    sin_dec, cos_dec = np.sin(dec), np.cos(dec)
    zeros = np.zeros_like(ra)
    # mat shape: (3 uvw, 3 xyz) or (3 uvw, 3 xyz, time)
    mat = np.array(
        [
            [-sin_ra, cos_ra, zeros],
            [-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec],
            [cos_dec * cos_ra, cos_dec * sin_ra, sin_dec],
        ]
    )

    if mat.ndim == 2:
        uvw = np.einsum("ij,jbt->ibt", mat, b_gcrs, optimize=True)
    else:
        uvw = np.einsum("ijt,jbt->ibt", mat, b_gcrs, optimize=True)
    uvw = uvw * u.m

    logger.debug(f"{uvw.shape=}")

    if flip_uvw_sign:
        logger.warning("Flipping sign of UVWs!")
        uvw *= -1

    return UVWs(uvws=uvw, hour_angles=hour_angles, baselines=baselines)


@dataclass
class SunScale:
    """Describes the (u,v)-scales sensitive to angular scales of the Sun"""

    min_scale_chan_lambda: u.Quantity
    """The distance that corresponds to an angular scale scaled to each channel set using the minimum angular scale"""
    chan_lambda: u.Quantity
    """The wavelength of each channel"""
    min_scale_deg: float
    """The minimum angular scale used for baseline flagging"""


def compute_sun_uv_scales(
    chan_freqs: u.Quantity,
    min_scale: u.Quantity = 0.075 * u.deg,
) -> SunScale:
    """Angular scales and the corresponding (u,v)-distances sensitive to them.

    Args:
        chan_freqs (u.Quantity): The per-channel frequencies
        min_scale (u.Quantity, optional): The minimum angular scale to project. Defaults to 0.075*u.deg.

    Returns:
        SunScale: The sun scales in distances
    """
    chan_lambda_m = np.squeeze((speed_of_light / chan_freqs).to(u.m))

    sun_min_scale_chan_lambda = chan_lambda_m / min_scale.to(u.rad).value

    return SunScale(
        min_scale_chan_lambda=sun_min_scale_chan_lambda,
        chan_lambda=chan_lambda_m,
        min_scale_deg=min_scale,
    )


def get_sun_uv_scales_from_tables(
    open_ms_tables: OpenMSTables,
    min_scale: u.Quantity = 0.075 * u.deg,
) -> SunScale:
    """Sun (u,v)-scales from the CHAN_FREQ of open MS tables."""
    chan_freqs = open_ms_tables.spw_table.getcol("CHAN_FREQ")[0] * u.Hz
    return compute_sun_uv_scales(chan_freqs=chan_freqs, min_scale=min_scale)


def get_sun_uv_scales(
    ms_path: Path,
    min_scale: u.Quantity = 0.075 * u.deg,
) -> SunScale:
    """Compute the angular scales and the corresponding (u,v)-distances that
    would be sensitive to them.

    Args:
        ms_path (Path): The measurement set to consider, where frequency information is extracted from
        min_scale (u.Quantity, optional): The minimum angular scale that will be projected and flgged. Defaults to 0.075*u.deg.

    Returns:
        SunScale: The sun scales in distances
    """
    with get_open_ms_tables(ms_path) as open_ms_tables:
        return get_sun_uv_scales_from_tables(
            open_ms_tables=open_ms_tables, min_scale=min_scale
        )


@dataclass
class BaselineFlagSummary:
    """Container to capture the flagged baselines statistics"""

    uvw_flag_perc: float
    """The percentage of flags to add based on the uv-distance cut"""
    elevation_flag_perc: float
    """The percentage of flags to add based on the elevation cut"""
    jolly_flag_perc: float
    """The percentage of new to add based on both criteria"""


def log_summaries(
    summary: dict[tuple[int, int], BaselineFlagSummary],
    min_horizon_lim: u.Quantity,
    max_horizon_lim: u.Quantity,
    min_sun_scale: u.Quantity,
    dry_run: bool = False,
) -> None:
    """Log the flagging statistics made throughout the `uvw_flagger`.

    Args:
        summary (dict[tuple[int, int], BaselineFlagSummary]): Collection of flagging statistics accumulated when flagging
        min_horizon_lim (u.Quantity): The minimum horizon limit applied to the flagging.
        max_horizon_lim (u.Quantity): The maximum horizon limit applied to the flagging.
        min_sun_scale (u.Quantity): The sun scale used to compute the uv-distance limiter.
        dry_run (bool, optional): Indicates whether the flags were applied. Defaults to False.

    """
    logger.info("----------------------------------")
    logger.info("Flagging summary of modified flags")
    logger.info(f"Minimum Horizon Limit: {min_horizon_lim}")
    logger.info(f"Maximum Horizon Limit: {max_horizon_lim}")
    logger.info(f"Minimum Sun Scale: {min_sun_scale}")
    if dry_run:
        logger.info("(Dry run, not applying)")
    logger.info("----------------------------------")

    for ants, baseline_summary in summary.items():
        logger.info(
            f"({ants[0]:3d},{ants[1]:3d}): uvw {baseline_summary.uvw_flag_perc:>6.2f}% & elev. {baseline_summary.elevation_flag_perc:>6.2f}% = Applied {baseline_summary.jolly_flag_perc:>6.2f}%"
        )

    logger.info("\n")


@dataclass
class UVWFlagResult:
    """The per-baseline flag decision from the (u,v,w) and sun scales"""

    flags: dict[tuple[int, int], NDArray[np.bool_]]
    """Per-baseline (time, chan) flag mask, only for baselines with flags to add"""
    summary: dict[tuple[int, int], BaselineFlagSummary]
    """Per-baseline flagging statistics, keyed as ``flags``"""


def compute_uvw_flags(
    computed_uvws: UVWs,
    sun_scale: SunScale,
    min_horizon_lim: u.Quantity = -3 * u.deg,
    max_horizon_lim: u.Quantity = 90 * u.deg,
) -> UVWFlagResult:
    """Decide which visibilities to flag from the projected baselines and sun scales.

    The baseline length affected by the Sun is compared against the projected
    (u,v)-distance; visibilities are flagged where they are presumably sensitive
    to the Sun and the Sun is within the horizon limits.

    Args:
        computed_uvws (UVWs): The pre-computed UVWs and associated meta-data
        sun_scale (SunScale): The sun (u,v)-scales to compare against
        min_horizon_lim (u.Quantity, optional): The lower horizon limit. Defaults to -3*u.deg.
        max_horizon_lim (u.Quantity, optional): The upper horizon limit. Defaults to 90*u.deg.

    Returns:
        UVWFlagResult: The per-baseline flag masks and statistics
    """
    baselines = computed_uvws.baselines
    elevation_curve = computed_uvws.hour_angles.elevation

    flags: dict[tuple[int, int], NDArray[np.bool_]] = {}
    summary: dict[tuple[int, int], BaselineFlagSummary] = {}

    for ant_1, ant_2 in baselines.b_map:
        logger.debug(f"Processing {ant_1=} {ant_2=}")

        # Get the UVWs and for the baseline and calculate the uv-distance
        b_idx = baselines.b_map[(ant_1, ant_2)]
        uvws_bt = computed_uvws.uvws[:, b_idx]
        uv_dist = np.sqrt((uvws_bt[0]) ** 2 + (uvws_bt[1]) ** 2).to(u.m).value

        # The max angular scale corresponds to the shortest uv-distance
        # The min angular scale corresponds to the longest uv-distance
        flag_uv_dist = (
            uv_dist[:, None] <= sun_scale.min_scale_chan_lambda.to(u.m).value[None, :]
        )
        flag_elevation = (min_horizon_lim < elevation_curve)[:, None] & (
            elevation_curve <= max_horizon_lim
        )[:, None]

        all_flags = flag_uv_dist & flag_elevation

        # Only record baselines that actually gain flags
        if not np.any(all_flags):
            continue

        summary[(ant_1, ant_2)] = BaselineFlagSummary(
            uvw_flag_perc=np.sum(flag_uv_dist) / np.prod(flag_uv_dist.shape) * 100.0,
            elevation_flag_perc=np.sum(flag_elevation)
            / np.prod(flag_elevation.shape)
            * 100.0,
            jolly_flag_perc=np.sum(all_flags) / np.prod(all_flags.shape) * 100.0,
        )
        flags[(ant_1, ant_2)] = all_flags

    return UVWFlagResult(flags=flags, summary=summary)


def uvw_flagger(
    computed_uvws: UVWs,
    min_horizon_lim: u.Quantity = -3 * u.deg,
    max_horizon_lim: u.Quantity = 90 * u.deg,
    min_sun_scale: u.Quantity = 0.075 * u.deg,
    dry_run: bool = False,
) -> Path:
    """Flag visibilities based on the (u, v, w)'s and assumed scales of
    the sun. The routine will compute ht ebaseline length affected by the Sun
    and then flagged visibilities where the projected (u,v)-distance towards
    the direction of the Sun and presumably sensitive.

    Args:
        computed_uvws (UVWs): The pre-computed UVWs and associated meta-data
        min_horizon_lim (u.Quantity, optional): The lower horixzon limit required for flagging to be applied. Defaults to -3*u.deg.
        max_horizon_lim (u.Quantity, optional): The upper horixzon limit required for flagging to be applied. Defaults to 90*u.deg.
        min_sun_scale (u.Quantity, options): The minimum angular scale to consider when flagging the projected baselines. Defaults to 0.075*u.deg.
        dry_run (bool, optional): Do not apply the flags to the measurement set. Defaults to False.


    Returns:
        Path: The path to the flagged measurement set
    """
    baselines = computed_uvws.baselines
    assert baselines.ms_path is not None, "baselines has no ms_path"
    ms_path = baselines.ms_path

    sun_scale = get_sun_uv_scales(ms_path=ms_path, min_scale=min_sun_scale)

    logger.info(f"Will be considering {len(baselines.b_map)} baselines")

    result = compute_uvw_flags(
        computed_uvws=computed_uvws,
        sun_scale=sun_scale,
        min_horizon_lim=min_horizon_lim,
        max_horizon_lim=max_horizon_lim,
    )

    log_summaries(
        summary=result.summary,
        min_horizon_lim=min_horizon_lim,
        max_horizon_lim=max_horizon_lim,
        min_sun_scale=min_sun_scale,
        dry_run=dry_run,
    )

    # Do not apply the flags mattteee
    if dry_run:
        return ms_path

    logger.info(f"Opening {ms_path=}")
    with table(str(ms_path), ack=False, readonly=False) as ms_tab:
        for (ant_1, ant_2), all_flags in tqdm(result.flags.items()):
            # Keeps ruff from complaining about variables that are only
            # referenced inside the taql string below
            _ = ms_tab, ant_1, ant_2

            with taql(
                "select from $ms_tab where ANTENNA1 == $ant_1 and ANTENNA2 == $ant_2",
            ) as subtab:
                flags = subtab.getcol("FLAG")[:]
                total_flags = flags | all_flags[..., None]

                subtab.putcol("FLAG", total_flags)
                subtab.flush()

    return ms_path
