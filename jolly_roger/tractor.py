from __future__ import annotations

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from time import time
from typing import Any, cast

import astropy.units as u
import matplotlib as mpl
import numpy as np
from astropy.constants import c as speed_of_light
from astropy.coordinates import (
    SkyCoord,
)
from astropy.time import Time
from capn_crunch import BaseOptions, add_options_to_parser, create_options_from_parser
from casacore.tables import makecoldesc, table, taql
from numpy.typing import NDArray
from pydantic import Field
from tqdm.auto import tqdm

from jolly_roger.baselines import (
    BaselineData,
    OpenMSTables,
    _get_antenna_names,
    beam_fraction_to_radius,
    get_baseline_data,
    get_dish_diameter,
    get_open_ms_tables,
)
from jolly_roger.delays import DelayTime, data_to_delay_time, delay_time_to_data
from jolly_roger.history import add_history, dataclass_to_app_params
from jolly_roger.lines import (
    LineImpactSummary,
    describe_line_impact,
    summarise_line_impact,
)
from jolly_roger.logging import logger
from jolly_roger.plots import plot_baseline_comparison_data
from jolly_roger.rates import (
    RateFilterPayload,
    RateFilterRun,
    RateFilterSettings,
    RowUpdate,
    SegmentFilter,
    describe_rate_filter,
    filter_segment,
    flush_rate_filter,
    make_rate_filter_run,
    needed_duration_s,
    rate_separation_hz,
    update_rate_filter,
)
from jolly_roger.response import (
    calculate_expected_sinc_width,
    get_delay_of_nth_sidelobe,
)
from jolly_roger.tapering.tukey import (
    TukeyKernelSummary,
    describe_tukey_kernel,
    get_2d_taper,
    summarise_tukey_kernel,
)
from jolly_roger.utils import log_dataclass_attributes, log_jolly_roger_version
from jolly_roger.uvws import (
    WDelays,
    get_object_delay_from_tables,
    object_half_width_s,
)
from jolly_roger.weights import scale_multiple_weights, select_weight_columns
from jolly_roger.wrap import (
    axis_half_period,
    calculate_nyquist_zone,
    symmetric_domain_wrap,
)


def tukey_taper(
    x: np.typing.NDArray[np.floating[Any]],
    outer_width: float,
    tukey_width: float,
    tukey_x_offset: NDArray[np.floating[Any]] | None = None,
) -> np.ndarray:
    """Describes a tukey window function spanning a -x.min() to x.max() range. In the base case
    the tukey window is centred on 0.0. The ``outer_width`` defines where the window is
    0.0. They `tukey_width` defines the width of the region where the function transitions
    from 1.0 to 0.0.


    This is to say that:

    >> x > |outer_width| = 0
    >> x < (outer_width - tukey_width) = 1

    Between these two bounds the window follows a `1 - cos` type shape.

    Args:
        x (np.typing.NDArray[np.floating[Any]]): The intervals to evaluate over. Internally these are concerted to the +/- pi domain
        outer_width (float, optional): The +/- boundary beyond which is 0.0.
        tukey_width (float, optional): Describes the width that the transition from 1.0 to 0.0 occurs.
        tukey_x_offset (NDArray[np.floating[Any]] | None, optional): Sets a new zero point (center of window). Defaults to None.
        notch (bool, optional): Will the taper be used for a notch filter? Defaults to True.

    Returns:
        np.ndarray: The tukey window function
    """
    # Copy to avoid side-effects
    x_local = x.copy()

    if np.any((outer_width - tukey_width) < 0.0):
        # If this is true than the two 'transition' regions between 1 and 0 overlap.
        # This should not happen, so we simply will make it so no '1' region. In this extreme
        # the window is just a 1 - cos function
        logger.warning(
            f"{outer_width=} and {tukey_width=}, which create overlapping bounds. Setting tukey_width={outer_width}"
        )
        tukey_width = outer_width

    if tukey_x_offset is not None:
        # Save the original maximum of the input domain before any shifting ...
        original_x_local_maximum = np.max(x_local)
        x_local = x_local[:, None] - tukey_x_offset[None, :]

        # ... so that the original maximum is used in the unwrapping
        x_local = symmetric_domain_wrap(
            values=x_local, upper_limit=original_x_local_maximum
        )

    taper = np.ones_like(x_local)
    # Fully zero region
    taper[np.abs(x_local) > outer_width] = 0

    # Transition regions
    left_idx = (-outer_width <= x_local) & (x_local <= -outer_width + tukey_width)
    right_idx = (outer_width - tukey_width <= x_local) & (x_local <= outer_width)

    taper[left_idx] = (
        1 - np.cos(np.pi * (x_local[left_idx] + outer_width) / tukey_width)
    ) / 2

    taper[right_idx] = (
        1 - np.cos(np.pi * (outer_width - x_local[right_idx]) / tukey_width)
    ) / 2

    return taper


@dataclass
class DataChunkArray:
    """Container for a chunk of data"""

    data: NDArray[np.complexfloating]
    """The data from the nominated data column loaded"""
    flags: NDArray[np.bool_]
    """Flags that correspond to the loaded data"""
    uvws: NDArray[np.floating[Any]]
    """The uvw coordinates for each loaded data record"""
    time_centroid: NDArray[np.floating[Any]]
    """The time of each data record"""
    ant_1: NDArray[np.int64]
    """Antenna 1 that formed the baseline"""
    ant_2: NDArray[np.int64]
    """Antenna 2 that formed the baseline"""
    row_start: int
    """The starting row of the portion of data loaded"""
    chunk_size: int
    """The size of the data chunk loaded (may be larger if this is the last record)"""
    weights: dict[str, NDArray[np.floating[Any]]] | None = None
    """The weights associated with the data. Key is the column name and the mapped value are the corresponding weights. Only used if reweighting is activated. Defaults to None."""


@dataclass
class DataChunk:
    """Container for a collection of data and associated metadata.
    Here data are drawn from a series of rows.

    Only ``masked_data``, ``freq_chan``, ``time_mjds``, ``ant_1``, ``ant_2`` and
    ``chunk_size`` are consumed by the compute path, so the remaining fields
    carry measurement-set-only bookkeeping and default to sentinels. This lets a
    caller drive the taper directly from arrays without a measurement set.
    """

    masked_data: np.ma.MaskedArray
    """The baseline data, masked where flags are set. shape=(time, chan, pol)"""
    freq_chan: u.Quantity
    """The frequency channels corresponding to the data."""
    time_mjds: NDArray[np.floating[Any]]
    """The raw time extracted from the measurement set in MJDs"""
    ant_1: NDArray[np.int64]
    """The first antenna in the baseline."""
    ant_2: NDArray[np.int64]
    """The second antenna in the baseline."""
    chunk_size: int
    """Size of the chunked portion of the data"""
    phase_center: SkyCoord | None = None
    """The target sky coordinate for the baseline."""
    uvws_phase_center: u.Quantity | None = None
    """The UVW coordinates of the phase center of the baseline."""
    row_start: int = 0
    """Starting row index of the data"""
    weights: dict[str, NDArray[np.floating[Any]]] | None = None
    """The weights associated with the data. Key is the column name and the mapped value are the corresponding weights. Only used if reweighting is activated. Defaults to None."""

    @property
    def time(self) -> Time:
        """The observation times, derived from the raw MJD seconds."""
        return Time(self.time_mjds * u.s, format="mjd", scale="utc")


def _get_data_chunk_from_main_table(
    ms_table: table,
    chunk_size: int,
    data_column: str,
    weight_columns: Sequence[str] | None = None,
) -> Generator[DataChunkArray, None, None]:
    """Return an appropriately size data chunk from the main
    table of a measurement set. These data are ase they are
    in the measurement set without any additional scaling
    or unit adjustments.

    Weights are only returned if the ``weight_column`` is
    set. No distinction is made between a WEIGHT float or
    a WEIGHT spectrum type data. No attempt to validate
    existence of ``weight_column`` is made.

    Args:
        ms_table (table): The opened main table of a measurement set
        chunk_size (int): The size of the data to chunk and return
        data_column (str): The data column to be returned
        weight_columns (Sequence[str] | None, optional): The weight columns to be returned. Defaults to None.

    Yields:
        Generator[DataChunkArray, None, None]: A segment of rows and columns
    """

    table_length = len(ms_table)
    logger.debug(f"Length of open table: {table_length} rows")

    lower_row = 0

    while lower_row < table_length:
        data = ms_table.getcol(data_column, startrow=lower_row, nrow=chunk_size)
        flags = ms_table.getcol("FLAG", startrow=lower_row, nrow=chunk_size)
        uvws = ms_table.getcol("UVW", startrow=lower_row, nrow=chunk_size)
        time_centroid = ms_table.getcol(
            "TIME_CENTROID", startrow=lower_row, nrow=chunk_size
        )
        ant_1 = ms_table.getcol("ANTENNA1", startrow=lower_row, nrow=chunk_size)
        ant_2 = ms_table.getcol("ANTENNA2", startrow=lower_row, nrow=chunk_size)

        weights: None | dict[str, NDArray[np.floating[Any]]] = None
        if weight_columns:
            weights = {
                weight_column: ms_table.getcol(
                    weight_column, startrow=lower_row, nrow=chunk_size
                )
                for weight_column in weight_columns
            }
            logger.debug(
                f"Getting weights for {weight_columns=} {lower_row} {chunk_size}"
            )

        yield DataChunkArray(
            data=data,
            flags=flags,
            uvws=uvws,
            time_centroid=time_centroid,
            ant_1=ant_1,
            ant_2=ant_2,
            row_start=lower_row,
            chunk_size=chunk_size,
            weights=weights,
        )

        lower_row += chunk_size


def build_data_chunk(
    chunk_array: DataChunkArray,
    freq_chan: u.Quantity,
    phase_dir: SkyCoord,
) -> DataChunk:
    """Attach astropy units/quantities to a raw ``DataChunkArray``.

    Args:
        chunk_array (DataChunkArray): The raw chunk of rows as read from the MS
        freq_chan (u.Quantity): The per-channel frequencies of the MS
        phase_dir (SkyCoord): The phase direction of the MS

    Returns:
        DataChunk: The chunk with units attached
    """
    uvws_phase_center = chunk_array.uvws * u.m
    masked_data = np.ma.masked_array(chunk_array.data, mask=chunk_array.flags)

    return DataChunk(
        masked_data=masked_data,
        freq_chan=freq_chan,
        phase_center=phase_dir,
        uvws_phase_center=uvws_phase_center,
        time_mjds=chunk_array.time_centroid,
        ant_1=chunk_array.ant_1,
        ant_2=chunk_array.ant_2,
        row_start=chunk_array.row_start,
        chunk_size=chunk_array.chunk_size,
        weights=chunk_array.weights,
    )


def get_data_chunks(
    open_ms_tables: OpenMSTables,
    chunk_size: int,
    data_column: str,
    weight_columns: Sequence[str] | None = None,
) -> Generator[DataChunk, None, None]:
    """Yield a collection of rows with appropriate units
    attached to the quantities. These quantities are not
    the same data encoded in the measurement set, e.g.
    masked array has been formed, astropy units have
    been attached.

    Args:
        open_ms_tables (OpenMSTables): References to open tables from the measurement set
        chunk_size (int): The number of rows to return at a time
        data_column (str): The data column that would be modified
        weight_columns (Sequence[str] | None, optional): The weight columns that would be modified if specified. Defaults to None.

    Yields:
        Generator[DataChunk, None, None]: Representation of the current chunk of rows
    """
    freq_chan = open_ms_tables.spw_table.getcol("CHAN_FREQ").squeeze() * u.Hz
    phase_dir = open_ms_tables.phase_dir

    for data_chunk_array in _get_data_chunk_from_main_table(
        ms_table=open_ms_tables.main_table,
        chunk_size=chunk_size,
        data_column=data_column,
        weight_columns=weight_columns,
    ):
        yield build_data_chunk(
            chunk_array=data_chunk_array, freq_chan=freq_chan, phase_dir=phase_dir
        )


def get_multiple_data_chunks(
    open_ms_tables: OpenMSTables,
    chunk_size: int,
    data_column: str,
    number_of_chunks: int = 1,
    weight_columns: Sequence[str] | None = None,
) -> Generator[tuple[DataChunk, ...], None, None]:
    """
    Wrapper around ``get_data_chunks`` to yield a list of
    data chunks.

    Each data chunk is a collection of rows with appropriate units
    attached to the quantities. These quantities are not
    the same data encoded in the measurement set, e.g.
    masked array has been formed, astropy units have
    been attached.

    Args:
        open_ms_tables (OpenMSTables): References to open tables from the measurement set
        chunk_size (int): The number of rows to return at a time
        data_column (str): The data column that would be modified
        number_of_chunks (int, optional): The number of chunks to return on each yield. Defaults to 1.
        weight_columns (Sequence[str] | None, optional): The weight columns that would be modified if specified. Defaults to None.

    Yields:
        Generator[tuple[DataChunk, ...], None, None]: Representation of the current chunk of rows
    """
    # To hold the set of data chunks
    base_chunks: list[DataChunk] = []

    # We are using the existing generator. Termination should be
    # straightforward.
    for data_chunk in get_data_chunks(
        open_ms_tables=open_ms_tables,
        chunk_size=chunk_size,
        data_column=data_column,
        weight_columns=weight_columns,
    ):
        base_chunks.append(data_chunk)

        # Once we hit the numbner of requested chunks return them, then empty
        if len(base_chunks) == number_of_chunks:
            yield tuple(base_chunks)
            base_chunks = []

    # Throw out any left overs
    if len(base_chunks) > 0:
        yield tuple(base_chunks)


def add_output_column(
    tab: table,
    data_column: str = "DATA",
    output_column: str = "CORRECTED_DATA",
    overwrite: bool = False,
    copy_column_data: bool = False,
) -> bool:
    """Add in the output data column where the modified data
    will be recorded

    Args:
        tab (table): Open reference to the table to modify
        data_column (str, optional): The base data column the new will be based from. Defaults to "DATA".
        output_column (str, optional): The new data column to be created. Defaults to "CORRECTED_DATA".
        overwrite (bool, optional): Whether to overwrite the new output column. Defaults to False.
        copy_column_data (bool, optional): Copy the original data over to the output column. Defaults to False.

    Retuurns:
        bool: Indicates whether output column is empty (True) or contains data (False). This is useful for determining whether to write back to the MS after applying the taper.

    Raises:
        ValueError: Raised if the output column already exists and overwrite is False

    """
    column_is_empty: bool = True
    colnames = tab.colnames()
    if output_column in colnames:
        if not overwrite:
            msg = f"Output column {output_column} already exists in the measurement set. Not overwriting."
            raise ValueError(msg)

        logger.warning(
            f"Output column {output_column} already exists in the measurement set. Will be overwritten!"
        )
        column_is_empty = False
    else:
        logger.info(f"Adding {output_column=}")
        desc = makecoldesc(data_column, tab.getcoldesc(data_column))
        desc["name"] = output_column
        tab.addcols(desc)
        tab.flush()
        column_is_empty = True

    if copy_column_data:
        logger.info(f"Copying {data_column=} to {output_column=}")
        taql(f"UPDATE $tab SET {output_column}={data_column}")
        column_is_empty = False

    return column_is_empty


def write_output_column(
    ms_path: Path,
    output_column: str,
    baseline_data: BaselineData,
    update_flags: bool = False,
) -> None:
    """Write the output column to the measurement set."""
    ant_1 = baseline_data.ant_1
    ant_2 = baseline_data.ant_2
    _ = ant_1, ant_2
    logger.info(f"Writing {output_column=} for baseline {ant_1} {ant_2}")
    with table(str(ms_path), readonly=False, ack=False) as tab:
        colnames = tab.colnames()
        if output_column not in colnames:
            msg = f"Output column {output_column} does not exist in the measurement set. Cannot write data."
            raise ValueError(msg)

        with taql(
            "select from $tab where ANTENNA1 == $ant_1 and ANTENNA2 == $ant_2",
        ) as subtab:
            logger.info(f"Writing {output_column=}")
            subtab.putcol(output_column, baseline_data.masked_data.filled(0 + 0j))
            if update_flags:
                # If we want to update the flags, we need to set the flags to False
                # for the output column
                subtab.putcol("FLAG", baseline_data.masked_data.mask)
            subtab.flush()


def get_plot_baselines(
    open_ms_tables: OpenMSTables, max_baselines: int
) -> NDArray[np.int_]:
    """The first ``max_baselines`` cross-correlations in the measurement set, as (ANTENNA1, ANTENNA2)"""
    pairs = np.stack(
        [
            open_ms_tables.main_table.getcol("ANTENNA1"),
            open_ms_tables.main_table.getcol("ANTENNA2"),
        ],
        axis=1,
    )
    return np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)[:max_baselines]


def read_baseline_flags(
    open_ms_tables: OpenMSTables, baselines: NDArray[np.int_]
) -> dict[tuple[int, int], NDArray[np.bool_]]:
    """The FLAG column of each baseline, e.g. to plot the data as they were before a run"""
    flags = {}
    for ant_1, ant_2 in baselines:
        with open_ms_tables.main_table.query(
            f"ANTENNA1=={ant_1} AND ANTENNA2=={ant_2}", columns="FLAG"
        ) as subtable:
            flags[(int(ant_1), int(ant_2))] = subtable.getcol("FLAG")
    return flags


def make_plot_results(
    open_ms_tables: OpenMSTables,
    data_column: str,
    output_column: str,
    target: str | None = None,
    w_delays: WDelays | list[WDelays] | None = None,
    outer_width_ns: float | None = None,
    max_baselines: int = 10,
    delay_rate: bool = False,
    before_flags: dict[tuple[int, int], NDArray[np.bool_]] | None = None,
    beam_delay_s: float = 0.0,
) -> list[Path]:
    """Create plots useful for diagnostics

    Args:
        open_ms_tables (OpenMSTables): Collection of open MS tables describing data to be modified
        data_column (str): The 'before' data
        output_column (str): The output 'after' data
        target (str): Object nulling was directed towards
        w_delays (WDelays | None, optional): Description of a track through delay space. If ``None`` some plotting will be skipped. Defaults to None.
        outer_width_ns (float | None, optional): Size, in nanoseconds, of the tukey taper. Defaults to None.
        max_baselines (int, optional): The maximum number of baseline plots to create. Defaults to 10.
        delay_rate (bool, optional): Add a row in fringe rate and delay to each baseline's plot. Defaults to False.
        before_flags (dict[tuple[int, int], NDArray[np.bool_]] | None, optional): Flags of each baseline before the run, from ``read_baseline_flags``, for the 'before' data. If None the current flags are used. Defaults to None.
        beam_delay_s (float, optional): Spread in delay from the primary beam, D / c, which with each object's disc widens the notch drawn. Defaults to 0.0.

    Returns:
        list[Path]: Collection of paths to use
    """
    assert max_baselines > 0, f"{max_baselines=}, but should be at least 1"

    output_paths = []
    output_dir = open_ms_tables.ms_path.parent / "plots"
    output_dir.mkdir(exist_ok=True, parents=True)

    b_idx = get_plot_baselines(open_ms_tables, max_baselines)
    logger.info(f"Plotting {len(b_idx)} baselines")

    for baseline, (ant_1, ant_2) in enumerate(b_idx):
        logger.info(f"Plotting baseline={baseline + 1}")

        before_baseline_data = get_baseline_data(
            open_ms_tables=open_ms_tables,
            ant_1=ant_1,
            ant_2=ant_2,
            data_column=data_column,
        )
        if before_flags is not None:
            before_baseline_data = replace(
                before_baseline_data,
                masked_data=np.ma.masked_array(
                    before_baseline_data.masked_data.data,
                    mask=before_flags[(int(ant_1), int(ant_2))],
                ),
            )
        after_baseline_data = get_baseline_data(
            open_ms_tables=open_ms_tables,
            ant_1=ant_1,
            ant_2=ant_2,
            data_column=output_column,
        )
        before_delays = data_to_delay_time(data=before_baseline_data)
        after_delays = data_to_delay_time(data=after_baseline_data)

        ms_name = open_ms_tables.ms_path.name
        name_components = [
            ms_name,
            "baseline_data",
            f"{before_baseline_data.ant_1}",
            f"{before_baseline_data.ant_2}",
        ]
        if target:
            name_components.append(target)
        elif target is None and w_delays is not None:
            name_components.append(
                w_delays.object_name if isinstance(w_delays, WDelays) else "multi"
            )
        else:
            name_components.append("none")

        name_components.append("comparison.png")
        output_path = output_dir / f"{'_'.join(name_components)}"

        logger.info("Creating figure")
        # TODO: the baseline data and delay times could be put into a single
        # structure to pass around easier.
        plot_path = plot_baseline_comparison_data(
            before_baseline_data=before_baseline_data,
            after_baseline_data=after_baseline_data,
            before_delays=before_delays,
            after_delays=after_delays,
            output_path=output_path,
            w_delays=w_delays,
            outer_width_ns=outer_width_ns,
            delay_rate=delay_rate,
            beam_delay_s=beam_delay_s,
        )
        logger.info(f"Have written {output_path=}")
        output_paths.append(plot_path)

    return output_paths


def _get_baseline_time_indicies(
    w_delays: WDelays, data_chunk: DataChunk
) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
    """Extract the mappings into the data array"""

    # When computing uvws we have ignored auto-correlations!
    # TODO: Either extend the uvw calculations to include auto-correlations
    # or ignore them during iterations. Certainly the former is the better
    # approach.

    # Again, note the auto-correlations are ignored!!! Here be pirates mate
    baseline_idx = np.array(
        [
            w_delays.b_map[(int(ant_1), int(ant_2))] if ant_1 != ant_2 else 0
            for ant_1, ant_2 in zip(data_chunk.ant_1, data_chunk.ant_2, strict=False)
        ]
    )

    time_idx = np.array(
        [w_delays.time_map[time * u.s] for time in data_chunk.time_mjds]
    )

    return baseline_idx, time_idx


@dataclass
class TaperResult:
    """Simple container to help ensure consistent and trackable behaviour
    across levels
    """

    attached_payload: bool = False
    """Indicates whether anything to do."""
    taper: NDArray[np.floating[Any]] | None = None
    """The taper to apply. If None nothing to do."""
    update_flags: bool = False
    """Indicates whether flags need to be updated"""
    flags: NDArray[np.bool_] | None = None
    """The fupdated flags"""
    delay_time: DelayTime | None = None
    """The delay_time taper was constructede against"""
    delay_contaminated: NDArray[np.bool_] | None = None
    """Rows flagged because the notch meets the field"""


def find_idx_of_closest_delay(x: u.Quantity, object_delays: u.Quantity) -> NDArray[int]:
    """Identify the index in `x` whose element's value is closest
    to the items described in `object_delays`. The `x` remains
    unchanged for all comparison through to `object_delays`.

    Args:
        x (u.Quantity): The array to search for the closest index of (e.g. the delay time spectrum)
        object_delays (u.Quantity): The target values to find matches for

    Returns:
        NDArray[np.int]: The index into `x` where the is closest to values in `object_delays`
    """
    # Attempt to identify the closest idx in time
    diffs = x[:, None] - object_delays[None, :]
    diffs = np.abs(diffs)

    return np.argmin(diffs, axis=0)


def apply_roll_for_taper(
    taper: NDArray[np.floating[Any]], shifts: NDArray[int]
) -> NDArray[np.floating[Any]]:
    """Roll the delay time of each row by a specified number of elements

    The taper should be of shape (no_rows, no_delay_time). The n'th ``shifts``
    will be used to roll the delay time of the n'th row by that value

    Args:
        taper (NDArray[np.floating[Any]]): The taper to modified
        shifts (NDArray[np.int]): The shifts to apply to the delay time for each row

    Returns:
        NDArray[np.floating[Any]]: The shifted taper
    """

    no_rows, no_times = taper.shape
    time_indices = np.arange(no_times)
    # Subtracting shifts moves elements to the right (standard roll behavior)
    shifted_indices = (time_indices - shifts[:, np.newaxis]) % no_times

    # 2. Use advanced indexing to construct the result
    return taper[np.arange(no_rows)[:, np.newaxis], shifted_indices]


def make_search_window(x: u.Quantity, width_ns: float) -> NDArray[np.bool_]:
    """Little helper to test to make sure that the guard window is
    formed with Trues at center"""

    delay_time_ns = x.to("ns").value
    return np.abs(delay_time_ns) < width_ns


def compute_tukey_taper(
    data_chunk: DataChunk,
    tukey_tractor_options: TukeyTractorOptions,
    w_delays: WDelays,
    delay_time: DelayTime | None = None,
    sidelobe_offset: u.Quantity | None = None,
    beam_delay_s: float = 0.0,
) -> TaperResult:
    """Compute a tukey taper for a dataset and then apply it
    to the dataset. Here the data corresponds to a (chan, time, pol)
    array. Data is not necessarily a single baseline.

    The provided ``w_delays`` describes the object that nulling will be
    centred towards. This quantity may be derived in a number of ways, but
    in ``jolly_roger`` it is based on the difference of the w-coordinated
    towards these two directions. It should have a shape of [baselines, time]

    Args:
        data_chunk (DataChunk): The representation of the data with attached units
        tukey_tractor_options (TukeyTractorOptions): Options for the tukey taper
        w_delays (WDelays): The w-derived delays to apply.
        delay_time (DelayTime | None, optional): Optional pre-computed DelayTime object.
        sidelobe_offset (u.Quantity | None, optional): If provided, the tukey taper will be offset by this amount in delay space in order to target specific sidelobes of the response. Defaults to None.
        beam_delay_s (float, optional): Spread in delay of the object seen through the primary beam, D / c. The notch's half-width is ``outer_width_ns`` plus the object's disc extent plus this. Defaults to 0.0.

    Returns:
        TaperResult: Scaled complex visibilities, corresponding flags, and delays.
    """

    baseline_idx, time_idx = _get_baseline_time_indicies(
        w_delays=w_delays, data_chunk=data_chunk
    )

    # Delay with the elevation of the target object
    elevation_mask = w_delays.elevation < (
        tukey_tractor_options.elevation_cut_deg * u.deg
    )
    # Bail out early if there is nothing that can be done with this source
    if np.all(elevation_mask[time_idx]):
        return TaperResult(attached_payload=False)

    if delay_time is None:
        delay_time = data_to_delay_time(data=data_chunk)

    # Set up the offsets. By default we will be tapering around the field,
    # but should w_delays be specified these will be modified to direct
    # towards the nominated object in the if below
    tukey_x_offset: u.Quantity = np.zeros_like(delay_time.delay)

    original_tukey_x_offset = w_delays.w_delays[baseline_idx, time_idx]

    # Make a copy for later use post wrapping
    tukey_x_offset = original_tukey_x_offset.copy()
    if isinstance(sidelobe_offset, u.Quantity):
        tukey_x_offset += sidelobe_offset.to(u.s)

    # need to scale the x offset to the -pi to pi (radians) wrap
    # keeping units in seconds though
    # The delay should be symmetric
    tukey_x_offset_sec = symmetric_domain_wrap(
        values=tukey_x_offset.to("s").value,
        upper_limit=axis_half_period(delay_time.delay.to("s").value),
    )

    # The notch covers the object's disc and its spread through the primary
    # beam, plus outer_width_ns, on each row
    notch_half_width_s = tukey_tractor_options.outer_width_ns * 1e-9 + (
        object_half_width_s(w_delays, baseline_idx, time_idx, beam_delay_s)
    )

    # Make taper with all units in seconds
    taper = get_2d_taper(
        x=delay_time.delay.to("s").value,
        outer_width=notch_half_width_s,
        tukey_width=tukey_tractor_options.tukey_width_ns * 1e-9,
        tukey_offset=tukey_x_offset_sec,
    )

    # TODO: This pirate reckons that merging the masks together
    # into a single mask throughout may make things easier to
    # manage and visualise.

    # The use of the `tukey_x_offset` changes the
    # shape of the output array. The internals of that
    # function returns a different shape via the broadcasting

    taper = np.swapaxes(taper[:, :, None], 0, 1)
    # taper shape is [chunk_size, no_channels, no_pols]

    # The field null (delay 0) taper is needed both to gate the peak search
    # below and to compute the object/field crossing flags further down.
    field_outer_width = tukey_tractor_options.outer_width_ns * 1e-9
    if w_delays.guard_region is not None:
        field_outer_width += w_delays.guard_region[baseline_idx, time_idx].to("s").value

    field_taper = get_2d_taper(
        x=delay_time.delay.to("s").value,
        outer_width=field_outer_width,
        tukey_width=tukey_tractor_options.tukey_width_ns * 1e-9,
        tukey_offset=None,
    )
    # field_taper.shape is [no_channels, ]
    # We need to account for no broadcasting when offset is None
    # as the returned shape is different
    field_taper = np.swapaxes(field_taper[:, :, None], 0, 1)

    stokes_i_delay: NDArray[np.complexfloating[Any]] | None = None
    # Shift of the notch from the predicted delay, in seconds, when the peak is searched for
    shift_s = np.zeros(len(tukey_x_offset_sec))
    if tukey_tractor_options.peak_shift_search:
        # The formed stokes I spectrum code be reused later should
        # comparisons to field or minimum flux cuts are applied
        stokes_i_delay = np.sum(np.abs(delay_time.delay_time[..., [0, 3]]), axis=-1)
        # We have to get the closest element from the time and not the minimum of
        # the taper as the taper can have a 'top hat' zero region
        object_idx = find_idx_of_closest_delay(
            x=delay_time.delay, object_delays=tukey_x_offset_sec * u.s
        )

        if tukey_tractor_options.peak_shift_search_width_ns is None:
            # This isolates the spectrum of the source in delay space
            inverted_taper = (1.0 - taper)[..., 0]

            # Here the taper is used to isolate the objects spectrum, and
            # then we look for the peak. The taper should be reasonably well
            # constructed to be in approximately the right location
            object_response = inverted_taper * stokes_i_delay

        else:
            # a strict window has been provided that will be used to search
            # around the object. We will construct the window, roll it to
            # expected object position, then roll t he taper
            search_mask = make_search_window(
                x=delay_time.delay,
                width_ns=tukey_tractor_options.peak_shift_search_width_ns,
            )
            # Make the mask match t he shape of the data chunk. This is fine as the search width is
            # constant across all baselines/dimensions (unlike the guard zone)
            search_mask = np.broadcast_to(
                search_mask, (object_idx.size, search_mask.size)
            )
            # Rhw object idx is relative to the 0th element, but
            # the search mask is orientated around 0-seconds, which could be anywhere
            zero_idx = find_idx_of_closest_delay(
                x=delay_time.delay,
                object_delays=np.zeros_like(tukey_x_offset_sec) * u.s,
            )
            # Now roll the search window
            search_mask = apply_roll_for_taper(
                taper=search_mask, shifts=object_idx - zero_idx
            )
            # The mask should not be at the the object predicted position
            object_response = search_mask * stokes_i_delay

        # Now find the peak response and determine the shift
        peak_idx = np.argmax(object_response, axis=1)
        shifts = peak_idx - object_idx

        # Detection against the field is opt-in via compare_to_field: only then
        # do we refuse to move the null unless the in-window peak out-shines the
        # field. Without it the peak search is unguarded and a faint object can
        # let the null lock onto the field itself.
        if tukey_tractor_options.compare_to_field is not None:
            field_stats = np.max(stokes_i_delay * (1.0 - field_taper[..., 0]), axis=1)
            object_peak = np.max(object_response, axis=1)
            detected = (
                object_peak >= tukey_tractor_options.compare_to_field * field_stats
            )
            shifts = np.where(detected, shifts, 0)

        logger.info(f"{shifts=}")

        taper = apply_roll_for_taper(taper=taper[..., 0], shifts=shifts)[..., None]
        shift_s = shifts * float(np.mean(np.diff(delay_time.delay.to("s").value)))

    # apply the flags to ignore the tapering if the object is larger
    # than one wrap away
    # Calculate the offset account of nyquist sampling
    no_wraps_for_offset = calculate_nyquist_zone(
        values=original_tukey_x_offset.to("s").value,
        upper_limit=axis_half_period(delay_time.delay.to("s").value),
    )
    ignore_wrapping_for = (
        no_wraps_for_offset > tukey_tractor_options.ignore_nyquist_zone
    )
    taper[ignore_wrapping_for, :, :] = 1.0

    taper[elevation_mask[time_idx], :, :] = 1.0

    # Flag rows where the object's notch overlaps the field's protected range:
    # the object's delay is within the sum of their half-widths. Computed from
    # the delays rather than the sampled tapers, so it does not depend on where
    # the delay bins fall.
    object_delay_s = symmetric_domain_wrap(
        values=tukey_x_offset_sec + shift_s,
        upper_limit=axis_half_period(delay_time.delay.to("s").value),
    )
    intersecting_taper = (
        (np.abs(object_delay_s) < notch_half_width_s + field_outer_width)
        & ~ignore_wrapping_for
        & ~elevation_mask[time_idx]
    )

    # The guard region protects the field's main lobe: we flag the crossing
    # above, but never null inside it. Clamp the object taper back to 1 wherever
    # the field taper is active so the field data itself is left untouched.
    taper = np.where(field_taper != 1, 1.0, taper)

    # Here we consider what to do if want to compare brightness of the object in delay
    # space is less than that of the field. If the object is not detected we ought to
    # set the tape to 1 so the data are not modified
    if (
        tukey_tractor_options.compare_to_field is not None
        or tukey_tractor_options.object_minimum_flux is not None
    ):
        # The delay spectrum are complex quantities, and we need to compare
        # the flux
        # Make a stokes I type spectrum

        if stokes_i_delay is None:
            stokes_i_delay = np.abs(
                np.sum(delay_time.delay_time[..., [0, -1]], axis=-1)
            )

        _field_taper = np.squeeze(field_taper)
        field_stats = np.max(stokes_i_delay * (1.0 - _field_taper), axis=1)
        object_stats = np.max(stokes_i_delay * (1.0 - taper[..., 0]), axis=1)

        if tukey_tractor_options.compare_to_field is not None:
            flux_mask = (
                object_stats < tukey_tractor_options.compare_to_field * field_stats
            )

            # For any element where there is not enough flux set the taper so
            # it does not modify the data
            taper[flux_mask, :] = 1.0
        if tukey_tractor_options.object_minimum_flux is not None:
            min_flux_mask = object_stats < tukey_tractor_options.object_minimum_flux
            taper[min_flux_mask, :] = 1.0

    # # Should the data need to be modified in conjunction with the flags
    # taper[
    #     intersecting_taper &
    #     ~elevation_mask[time_idx] &
    #     ~ignore_wrapping_for
    # ] = 0.0
    # Update flags
    flags_to_return = np.zeros_like(data_chunk.masked_data.mask)
    if tukey_tractor_options.flag_overlap:
        flags_to_return[intersecting_taper] = True
    flags_to_return = (
        ~np.isfinite(data_chunk.masked_data.filled(np.nan)) | flags_to_return
    )

    return TaperResult(
        attached_payload=True,
        taper=taper,
        update_flags=np.any(flags_to_return),
        flags=flags_to_return,
        delay_time=delay_time,
        delay_contaminated=intersecting_taper,
    )


def apply_taper(
    data_chunk: DataChunk,
    delay_time: DelayTime,
    taper: NDArray[np.float64],
) -> DataChunk:
    # Delay-time is a 3D array: (time, delay, pol)
    # Taper is 1D: (delay,)
    tapered_delay_time_data_real = delay_time.delay_time.real * taper
    tapered_delay_time_data_imag = delay_time.delay_time.imag * taper
    tapered_delay_time_data = (
        tapered_delay_time_data_real + 1j * tapered_delay_time_data_imag
    )
    tapered_delay_time = delay_time
    tapered_delay_time.delay_time = tapered_delay_time_data

    tapered_data = delay_time_to_data(
        delay_time=tapered_delay_time,
        original_data=data_chunk,
    )
    logger.debug(f"{tapered_data.masked_data.shape=} {tapered_data.masked_data.dtype}")

    return tapered_data


@dataclass
class TaperedChunkResult:
    """ "Simple container for the application of tapered data and associated
    meta-data to write back to the MS
    """

    chunk_size: int
    """The size of the chunk this result represents"""
    nothing_to_do: bool = False
    """Simple flag indicating this chunk contains nothing that needs updating so can be skipped"""
    update_data: bool = False
    """Indicates whether the data chunk needs to be written back"""
    data_chunk: DataChunk | None = None
    """The data to write back"""
    update_flags: bool = False
    """"Indicates whether the flags need to be written back to MS"""
    flags: NDArray[np.bool_] | None = None
    """The flags to write back"""
    update_weights: bool = False
    """Indicates whether data should be written back to the MS"""
    weights: dict[str, NDArray[np.floating[Any]]] | None = None
    """The scaled weights that should be written back to the MS. The key is the column name and the mapped values are the corresponding scaled weights. If None nothing to write back."""
    rate_payload: RateFilterPayload | None = None
    """Rows for delay-rate filtering. None unless rate filtering."""


def make_rate_filter_payload(
    data_chunk: DataChunk,
    original_masked_data: np.ma.MaskedArray,
    w_delays_list: list[WDelays],
    object_contaminated: list[NDArray[np.bool_]],
) -> RateFilterPayload:
    """The rows of a chunk flagged in delay, and which are candidates for delay-rate filtering

    Args:
        data_chunk (DataChunk): The chunk, before nulling
        original_masked_data (np.ma.MaskedArray): The visibilities and flags the delay-rate filter starts from
        w_delays_list (list[WDelays]): The delays of each object to null
        object_contaminated (list[NDArray[np.bool_]]): Rows each object contaminates in delay

    Returns:
        RateFilterPayload: The rows, as needed by ``update_rate_filter``
    """
    n_rows = len(data_chunk.ant_1)
    baseline_idx, time_idx = _get_baseline_time_indicies(
        w_delays=w_delays_list[0], data_chunk=data_chunk
    )
    freq_hz = np.atleast_1d(data_chunk.freq_chan.to("Hz").value)
    delay_contaminated = np.zeros(n_rows, dtype=bool)
    needed_s = np.zeros(n_rows)
    for w_delays, contaminated in zip(w_delays_list, object_contaminated, strict=True):
        delay_contaminated |= contaminated
        object_needed_s = needed_duration_s(
            rate_separation_hz(
                w_delays=w_delays,
                baseline_idx=baseline_idx,
                time_idx=time_idx,
                freq_hz=freq_hz,
            )
        )
        needed_s = np.where(
            contaminated, np.maximum(needed_s, object_needed_s), needed_s
        )
    candidate = np.isfinite(needed_s)
    cross = data_chunk.ant_1 != data_chunk.ant_2
    return RateFilterPayload(
        rows=data_chunk.row_start + np.arange(n_rows),
        ant_1=np.asarray(data_chunk.ant_1),
        ant_2=np.asarray(data_chunk.ant_2),
        time_mjds=np.asarray(data_chunk.time_mjds, dtype=float),
        baseline_idx=baseline_idx,
        time_idx=time_idx,
        original_masked_data=original_masked_data,
        delay_contaminated=delay_contaminated & cross,
        candidate=candidate & delay_contaminated & cross,
        needed_s=needed_s,
        original_weights=data_chunk.weights,
    )


def compute_tukey_multi_taper(
    data_chunk: DataChunk,
    tukey_tractor_options: TukeyTractorOptions,
    w_delays_list: list[WDelays],
    beam_delay_s: float = 0.0,
) -> TaperedChunkResult:
    chunk_size = data_chunk.chunk_size
    original_masked_data = data_chunk.masked_data
    n_rows = len(data_chunk.ant_1)
    object_contaminated = [np.zeros(n_rows, dtype=bool) for _ in w_delays_list]

    outer_width = tukey_tractor_options.outer_width_ns * 1e-9 * u.s

    # Get the results for each object. Note reusing the delay_time object
    # to avoid unnecessary recomputes. Also why the for loop and not list comphrension
    delay_time: DelayTime | None = None
    taper_results = []
    for object_index, w_delays in enumerate(w_delays_list):
        taper_result = compute_tukey_taper(
            data_chunk=data_chunk,
            tukey_tractor_options=tukey_tractor_options,
            w_delays=w_delays,
            delay_time=delay_time,
            beam_delay_s=beam_delay_s,
        )
        # An object that is skipped (e.g. below the elevation cut) has no
        # delay_time, and should not discard the one formed for an earlier object
        if taper_result.delay_time is not None:
            delay_time = taper_result.delay_time
        if taper_result.delay_contaminated is not None:
            object_contaminated[object_index] |= taper_result.delay_contaminated
        taper_results.append(taper_result)

        if (
            not taper_result.attached_payload
            or tukey_tractor_options.nth_sidelobe_null is None
        ):
            continue

        # If sidelobe nulling is used than the outer_width has been configured
        # by the auto-size option
        for sign in (1, -1):
            for sidelobe in range(1, tukey_tractor_options.nth_sidelobe_null + 1):
                sidelobe_offset = get_delay_of_nth_sidelobe(
                    n=sidelobe, sinc_width=outer_width
                )
                taper_result = compute_tukey_taper(
                    data_chunk=data_chunk,
                    tukey_tractor_options=tukey_tractor_options,
                    w_delays=w_delays,
                    delay_time=delay_time,
                    sidelobe_offset=sidelobe_offset * sign,
                    beam_delay_s=beam_delay_s,
                )
                if taper_result.delay_time is not None:
                    delay_time = taper_result.delay_time
                if taper_result.delay_contaminated is not None:
                    object_contaminated[object_index] |= taper_result.delay_contaminated
                taper_results.append(taper_result)

    rate_payload = (
        make_rate_filter_payload(
            data_chunk=data_chunk,
            original_masked_data=original_masked_data,
            w_delays_list=w_delays_list,
            object_contaminated=object_contaminated,
        )
        if tukey_tractor_options.rate_filter
        else None
    )

    # Handle all the cases. If all data chunks showed nothing to do we can
    # return early and provide the original data back to the caller.
    if all(not taper_result.attached_payload for taper_result in taper_results):
        return TaperedChunkResult(
            chunk_size=chunk_size,
            nothing_to_do=True,
            data_chunk=data_chunk,
            rate_payload=rate_payload,
        )

    # Throw away objects that are unnecessary in subsequent stages
    taper_results = [
        taper_result for taper_result in taper_results if taper_result.attached_payload
    ]

    combined_taper = np.min(
        [
            taper_result.taper
            for taper_result in taper_results
            if taper_result.taper is not None
        ],
        axis=0,
    )

    update_flag_list = [
        taper_result.flags
        for taper_result in taper_results
        if taper_result.update_flags
    ]
    update_flags = len(update_flag_list) > 0

    combined_flags = (
        np.sum(update_flag_list, axis=0).astype(bool) if update_flags else None
    )

    tapered_data = apply_taper(
        data_chunk=data_chunk,
        delay_time=cast(DelayTime, delay_time),
        taper=combined_taper,
    )

    # Should weights be provided to the DataChunk than it is assumed that they
    # need to be scaleded based on the final taper. The driving functions that
    # call into this multi tractor are responsible to writing this back out to
    # the appropriate coluumn
    scaled_weights: None | dict[str, NDArray[np.floating[Any]]] = None
    update_weights = False
    if data_chunk.weights is not None:
        scaled_weights = scale_multiple_weights(
            taper=combined_taper, weights=data_chunk.weights
        )

        # Should there actually be weights attached than at this point
        # in the code path there is a taper that has been applied.
        update_weights = True

    return TaperedChunkResult(
        chunk_size=chunk_size,
        nothing_to_do=False,
        update_data=True,
        data_chunk=tapered_data,
        update_flags=update_flags,
        flags=combined_flags,
        update_weights=update_weights,
        weights=scaled_weights,
        rate_payload=rate_payload,
    )


class TractorOptions(BaseOptions):
    """Options shared by every tractor: what to read and write, which objects to
    null, how to chunk the measurement set, and how to protect the field"""

    target_objects: tuple[str, ...] = ("sun",)
    """The target object to apply the delay towards."""
    object_radius_deg: tuple[float, ...] | None = None
    """Angular radius of each target object in degrees, in the order of target_objects. If None the Sun is 0.5 deg, the Moon 0.27 deg and anything else a point. Each object's disc, plus the primary beam's spread (D/c), widens tukey's notch beyond outer_width_ns and sets clean's band."""
    data_column: str = "DATA"
    """The visibility column to modify"""
    output_column: str = "CORRECTED_DATA"
    """The output column to be created with the modified data"""
    copy_column_data: bool = False
    """Copy the data from the data column to the output column before applying the taper"""
    dry_run: bool = False
    """Indicates whether the data will be written back to the measurement set"""
    make_plots: bool = False
    """Create a small set of diagnostic plots. This can be slow."""
    number_of_plots: int = 10
    """The number of output plots to make. Defaults to 10."""
    overwrite: bool = False
    """If the output column exists it will be overwritten"""
    chunk_size: int = 1000
    """Size of the row-wise chunking iterator"""
    elevation_cut_deg: float = -1.0
    """The elevation cut-off for the target object in degrees. Defaults to -1 degrees."""
    ignore_nyquist_zone: int = 2
    """Do not apply the tukey taper if object is beyond this Nyquist zone"""
    reverse_baselines: bool = False
    """Reverse baseline ordering"""
    flip_uvw_sign: bool = False
    """Flip the sign of UVWs (required for LOFAR)"""
    phase_dir_tolerance_m: float = 0.1
    """The largest difference, in metres, allowed between UVWs computed toward the phase direction and the UVW column before stopping. Raise it for telescopes whose UVW convention differs slightly (e.g. LOFAR)."""
    max_workers: int = 1
    """The number of compute processes to establish. Each process gets chunk_size of rows. If max_worker==1 all work is performed in main thread."""
    reweight: bool = False
    """Attempt to identify a WEIGHT-like column and rescale to indicate modified data. Defaults to False."""
    weight_column: str | None = None
    """The name of the WEIGHT-like column. If None when rewrite is True the WEIGHT-like column will be searched for. Defaults to None."""
    guard_field: bool = True
    """Protect a region around delay=0 sized from the field of view"""
    dish_diameter_m: float | None = None
    """Dish diameter in metres used to derive the nominal field of view (e.g. for the guard region), overriding DISH_DIAMETER in the measurement set's ANTENNA table. If None the ANTENNA table is used."""
    flag_overlap: bool = True
    """Flag rows where an object can not be separated from the field in delay. If False they are kept, with the object removed only outside the field's protected range."""
    guard_field_fraction: float = 0.1
    """The attenuation level of the main lobe to guard to, and should be in the range (0, 1). Values closer to zero correspond to a larger field-of-view, and hence a larger guard band in delay space. """


class RateFilterOptions(BaseOptions):
    """Options for delay-rate filtering, shared by the tractors"""

    rate_filter: bool = False
    """Recover rows flagged in delay by filtering in delay-rate where the object is separable from the field"""
    rate_filter_max_timesteps: int | None = Field(default=None, ge=1)
    """The most flagged rows of a baseline that the rate filter takes together. A longer run is split, which limits memory. Rows stay flagged where a piece is too short to separate an object from the field. If None a run is kept as long as it needs."""


class TukeyTractorOptions(TractorOptions, RateFilterOptions):
    """Options to describe the tukey taper to apply"""

    outer_width_ns: float = 10
    """The start of the tapering in nanoseconds"""
    tukey_width_ns: float = 10
    """The width of the tapered region in nanoseconds"""
    compare_to_field: float | None = None
    """Compare the source brightness in delay space to the field. If the source is fainter than the field multiplied by this factor, do not taper. Defaults to None."""
    auto_size: bool = False
    """Automatically size the outer width of the tukey taper based on the data"""
    nth_sidelobe_null: int | None = None
    """Null up to the N'th sidelobe. Only used in auto_size mode. Defaults to None."""
    object_minimum_flux: float | None = None
    """The minimum absolute flux an object should have (as measured in delay space in Jy) for it to be nulled"""
    peak_shift_search: bool = False
    """Search around the predicted delay for the peak in the delay spectrum to account for shifts (e.g. ionspheric shift, inaccuracies in prediction). """
    peak_shift_search_width_ns: float | None = None
    """If provided this will be used to set strong limits to search for a peak around a predicted objects position. If None when peak search is activated, the taper is used in stead."""


@dataclass(frozen=True)
class TukeyTractorResults:
    """Simple return set of results from the tractoring process"""

    ms_path: Path
    """Path to the measurement set that was modified"""
    output_column: str
    """The name of the column that has the modified/tapered visibilities"""
    output_plots: list[Path] | None = None
    """The output plots that were created, if any"""
    kernel_summary: TukeyKernelSummary | None = None
    """The convolution over frequency equivalent to the notch that was applied"""
    line_impacts: dict[str, LineImpactSummary] | None = None
    """The largest effect on spectral lines of nulling each object, keyed by object name"""


def compute_auto_taper_widths(
    freq_chan: u.Quantity, tukey_tractor_options: TukeyTractorOptions
) -> TukeyTractorOptions:
    """Derive the tukey taper widths from the expected size of the sinc
    function for the given channel frequencies.

    Args:
        freq_chan (u.Quantity): The per-channel frequencies of the MS
        tukey_tractor_options (TukeyTractorOptions): Tukey tractor options to inspect

    Returns:
        TukeyTractorOptions: Duplicate options as input, expect the specification of the taper is overwritten
    """
    sinc_width = calculate_expected_sinc_width(freqs=freq_chan)
    outer_width_ns = sinc_width.to("ns").value
    logger.info(f"Setting automatic {outer_width_ns=}")

    return tukey_tractor_options.with_options(
        outer_width_ns=outer_width_ns,
        tukey_width_ns=0.0,  # type: ignore[arg-type]
    )
    # TODO: Removing the type ignore above results in a mypy error in capn_crunch


def _set_auto_taper_widths(
    open_ms_tables: OpenMSTables, tukey_tractor_options: TukeyTractorOptions
) -> TukeyTractorOptions:
    """Obtain the expected size of the sinc function for the spectral information
    contained in the MS

    Args:
        open_ms_tables (OpenMSTables): Collection of MS tables to inspected
        tukey_tractor_options (TukeyTractorOptions): Tukey tractor options to inspect

    Returns:
        TukeyTractorOptions: Duplicate options as input, expect the specification of the taper is overwritten
    """
    freq_chan = open_ms_tables.spw_table.getcol("CHAN_FREQ").squeeze() * u.Hz
    return compute_auto_taper_widths(
        freq_chan=freq_chan, tukey_tractor_options=tukey_tractor_options
    )


def report_tukey_kernel(
    open_ms_tables: OpenMSTables, tukey_tractor_options: TukeyTractorOptions
) -> TukeyKernelSummary:
    """Log the convolution over frequency that the configured notch is equivalent
    to, and warn should the notch be narrower than the delay resolution

    Args:
        open_ms_tables (OpenMSTables): Collection of MS tables to inspect
        tukey_tractor_options (TukeyTractorOptions): The final (e.g. auto-sized) taper options

    Returns:
        TukeyKernelSummary: The size and reach of the equivalent kernel
    """
    freq_chan = np.atleast_1d(open_ms_tables.spw_table.getcol("CHAN_FREQ").squeeze())
    channel_width_hz = (
        float(np.abs(np.mean(np.diff(freq_chan)))) if len(freq_chan) > 1 else 0.0
    )
    sidelobes = tukey_tractor_options.nth_sidelobe_null or 0
    summary = summarise_tukey_kernel(
        outer_width_s=tukey_tractor_options.outer_width_ns * 1e-9,
        tukey_width_s=tukey_tractor_options.tukey_width_ns * 1e-9,
        channel_width_hz=channel_width_hz,
        bandwidth_hz=channel_width_hz * len(freq_chan),
        number_of_notches=1 + 2 * sidelobes,
    )
    logger.info(describe_tukey_kernel(summary))
    if not summary.resolved:
        logger.warning(
            f"The delay notch ({summary.effective_width_s * 1e9:.3g} ns) is narrower "
            f"than the delay resolution of the data ({summary.delay_resolution_s * 1e9:.3g} ns, "
            "one over the bandwidth), so it removes little or nothing. Consider --auto-size."
        )
    return summary


def describe_object_widths(w_delays_list: list[WDelays], beam_delay_s: float) -> str:
    """A plain description of how much each object widens its notch, for logs
    and the HISTORY table"""
    parts = []
    for w_delays in w_delays_list:
        half_width_s = object_half_width_s(
            w_delays, slice(None), slice(None), beam_delay_s
        )
        parts.append(
            f"{w_delays.object_name} (radius {w_delays.object_radius.to_value('deg'):.3g} deg): "
            f"{np.min(half_width_s) * 1e9:.3g} to {np.max(half_width_s) * 1e9:.3g} ns"
        )
    return (
        "Each notch is widened either side by its object's half-width in delay, "
        f"its disc plus {beam_delay_s * 1e9:.3g} ns for the primary beam (D/c): "
        + "; ".join(parts)
        + "."
    )


def report_line_impact(
    open_ms_tables: OpenMSTables,
    tukey_tractor_options: TukeyTractorOptions,
    w_delays_list: list[WDelays],
    kernel_summary: TukeyKernelSummary,
    beam_delay_s: float = 0.0,
) -> dict[str, LineImpactSummary]:
    """Predict, from geometry alone, the largest effect on spectral lines of
    nulling each object, and log it.

    A visibility is counted as modified when the object is above the elevation
    cut, within the allowed Nyquist zone, and no notch of any object meets the
    field (those visibilities are flagged instead). Tests on the data themselves
    (``compare_to_field``, ``object_minimum_flux``) may leave further visibilities
    untouched, so the prediction is an upper bound.

    Args:
        open_ms_tables (OpenMSTables): Collection of MS tables to inspect
        tukey_tractor_options (TukeyTractorOptions): The final (e.g. auto-sized) taper options
        w_delays_list (list[WDelays]): The delays of each nulled object
        kernel_summary (TukeyKernelSummary): The notch's equivalent kernel
        beam_delay_s (float, optional): Spread in delay from the primary beam, D / c, which widens each notch with the object's disc. Defaults to 0.0.

    Returns:
        dict[str, LineImpactSummary]: The summary for each object, keyed by name
    """
    freq_chan = np.atleast_1d(open_ms_tables.spw_table.getcol("CHAN_FREQ").squeeze())
    channel_width_hz = (
        float(np.abs(np.mean(np.diff(freq_chan)))) if len(freq_chan) > 1 else 0.0
    )
    half_period_s = 0.5 / channel_width_hz if channel_width_hz > 0 else np.inf
    outer_s = tukey_tractor_options.outer_width_ns * 1e-9

    sidelobes = tukey_tractor_options.nth_sidelobe_null or 0
    notch_offsets_s = [0.0] + [
        sign * get_delay_of_nth_sidelobe(n=n, sinc_width=outer_s * u.s).to("s").value
        for sign in (1, -1)
        for n in range(1, sidelobes + 1)
    ]

    active: list[NDArray[np.bool_]] = []
    nearest_notch_s: list[NDArray[np.floating[Any]]] = []
    half_widths_s: list[NDArray[np.floating[Any]]] = []
    flagged: NDArray[np.bool_] | None = None
    for w_delays in w_delays_list:
        object_s = w_delays.w_delays.to("s").value
        guard_s = (
            w_delays.guard_region.to("s").value
            if w_delays.guard_region is not None
            else np.zeros_like(object_s)
        )
        above = (
            w_delays.elevation.to("deg").value
            >= tukey_tractor_options.elevation_cut_deg
        )[None, :]
        in_zone = (
            calculate_nyquist_zone(values=object_s, upper_limit=half_period_s)
            <= tukey_tractor_options.ignore_nyquist_zone
        )
        notches_s = np.abs(
            symmetric_domain_wrap(
                values=object_s[None, ...] + np.array(notch_offsets_s)[:, None, None],
                upper_limit=half_period_s,
            )
        )
        is_active = above & in_zone
        half_width_s = object_half_width_s(
            w_delays, slice(None), slice(None), beam_delay_s
        )
        # Matches compute_tukey_taper: a notch reaching the field's protected
        # region flags the visibility instead of filtering it
        meets_field = np.any(
            notches_s < 2 * outer_s + (half_width_s + guard_s)[None, ...], axis=0
        )
        flagged_here = is_active & meets_field
        flagged = flagged_here if flagged is None else flagged | flagged_here
        active.append(is_active)
        nearest_notch_s.append(np.min(notches_s, axis=0))
        half_widths_s.append(half_width_s)

    summaries: dict[str, LineImpactSummary] = {}
    for w_delays, is_active, nearest_s, half_width_s in zip(
        w_delays_list, active, nearest_notch_s, half_widths_s, strict=True
    ):
        modified = is_active if flagged is None else is_active & ~flagged
        summary = summarise_line_impact(
            delay_separation_s=nearest_s[modified],
            # Each notch is widened by the object's half-width either side
            effective_width_s=kernel_summary.effective_width_s
            + 2 * half_width_s[modified],
            channel_width_hz=channel_width_hz,
            reference_frequency_hz=float(np.mean(freq_chan)),
            number_of_notches=kernel_summary.number_of_notches,
        )
        logger.info(describe_line_impact(w_delays.object_name, summary))
        summaries[w_delays.object_name] = summary

    return summaries


def write_back_results(
    open_ms_tables: OpenMSTables,
    taper_chunk_result: TaperedChunkResult,
    tukey_tractor_options: TractorOptions,
    write_back_required: bool,
    pbar: tqdm | None = None,
) -> None:
    """Write back data chunk results to the measurement set

    Args:
        open_ms_tables (OpenMSTables): The set of open handlers to the relevant measurement sets
        taper_chunk_result (TaperedChunkResult): The collect of results to consider around writing back
        tukey_tractor_options (TukeyTractorOptions): Options relevant to the data selection
        pbar (tqdm): A handler to the progress bar
        write_back_required (bool): Whether a write back is required in all cases
    """
    if pbar is not None:
        pbar.update(taper_chunk_result.chunk_size)

    if taper_chunk_result.nothing_to_do and not write_back_required:
        logger.debug("No attached data payload, skipping")
        return

    data_chunk = taper_chunk_result.data_chunk
    assert data_chunk is not None, f"{data_chunk=}, which should not happen"

    # Only update here is we pass the dry run check above. If data are not copied
    # upfront for new column than this is necessary
    if taper_chunk_result.update_data or write_back_required:
        open_ms_tables.main_table.putcol(
            columnname=tukey_tractor_options.output_column,
            value=data_chunk.masked_data,
            startrow=data_chunk.row_start,
            nrow=data_chunk.chunk_size,
        )
    else:
        logger.debug("No update of data required, skipping")
    if taper_chunk_result.update_flags:
        open_ms_tables.main_table.putcol(
            columnname="FLAG",
            value=taper_chunk_result.flags,
            startrow=data_chunk.row_start,
            nrow=data_chunk.chunk_size,
        )
    else:
        logger.debug("No updating of flags required, skipping for chunk")
    if taper_chunk_result.update_weights:
        logger.debug("Updating weights")
        assert taper_chunk_result.weights is not None, (
            "Expected weights to be attached, found None"
        )
        for (
            weight_column_name,
            scaled_weights,
        ) in taper_chunk_result.weights.items():
            open_ms_tables.main_table.putcol(
                columnname=weight_column_name,
                value=scaled_weights,
                startrow=data_chunk.row_start,
                nrow=data_chunk.chunk_size,
            )
    else:
        logger.debug("No updating of weights")


def make_tukey_rate_filter(
    open_ms_tables: OpenMSTables,
    tukey_tractor_options: TukeyTractorOptions,
    w_delays_list: list[WDelays],
    beam_delay_s: float = 0.0,
) -> RateFilterRun:
    """Delay-rate filter with the notch's delay widths, covering any nulled sidelobes

    Args:
        open_ms_tables (OpenMSTables): The open measurement set
        tukey_tractor_options (TukeyTractorOptions): The notch settings, after any auto-sizing
        w_delays_list (list[WDelays]): The delays of each object to null
        beam_delay_s (float, optional): Spread in delay from the primary beam, D / c, added to each object's half-width. Defaults to 0.0.

    Returns:
        RateFilterRun: The state for ``run_tractor_chunks``
    """
    outer_width_s = tukey_tractor_options.outer_width_ns * 1e-9
    delay_width_s = outer_width_s
    if tukey_tractor_options.nth_sidelobe_null is not None:
        delay_width_s = (
            get_delay_of_nth_sidelobe(
                n=tukey_tractor_options.nth_sidelobe_null, sinc_width=outer_width_s
            )
            .to("s")
            .value
            + outer_width_s
        )
    pad_timesteps = 16
    return make_rate_filter_run(
        settings=make_rate_filter_settings(
            open_ms_tables=open_ms_tables,
            tractor_options=tukey_tractor_options,
            w_delays_list=w_delays_list,
            segment_filter=partial(
                filter_segment,
                delay_width_s=delay_width_s,
                delay_roll_off_s=tukey_tractor_options.tukey_width_ns * 1e-9,
                roll_off_rows=pad_timesteps,
            ),
            field_delay_s=outer_width_s,
            pad_timesteps=pad_timesteps,
            beam_delay_s=beam_delay_s,
            max_timesteps=tukey_tractor_options.rate_filter_max_timesteps,
        )
    )


def make_rate_filter_settings(
    open_ms_tables: OpenMSTables,
    tractor_options: TractorOptions,
    w_delays_list: list[WDelays],
    segment_filter: SegmentFilter,
    field_delay_s: float,
    pad_timesteps: int = 16,
    beam_delay_s: float = 0.0,
    max_timesteps: int | None = None,
) -> RateFilterSettings:
    """Delay-rate filter settings shared by the tractors

    Args:
        open_ms_tables (OpenMSTables): The open measurement set
        tractor_options (TractorOptions): The elevation cut, Nyquist zone and plot settings
        w_delays_list (list[WDelays]): The delays of each object to null
        segment_filter (SegmentFilter): Removes the objects from each segment
        field_delay_s (float): Half-width of the field's delays before the guard band, in seconds
        pad_timesteps (int, optional): Clean rows either side of a segment. Defaults to 16.
        beam_delay_s (float, optional): Spread in delay from the primary beam, D / c, added to each object's half-width. Defaults to 0.0.
        max_timesteps (int | None, optional): The most flagged rows of a baseline filtered together. Defaults to None (no limit).

    Returns:
        RateFilterSettings: The settings for ``make_rate_filter_run``
    """
    plot_dir = None
    if tractor_options.make_plots:
        plot_dir = open_ms_tables.ms_path.parent / "plots"
        plot_dir.mkdir(exist_ok=True, parents=True)
    return RateFilterSettings(
        w_delays_list=w_delays_list,
        freq_hz=np.atleast_1d(
            open_ms_tables.spw_table.getcol("CHAN_FREQ").squeeze()
        ).astype(float),
        segment_filter=segment_filter,
        field_delay_s=field_delay_s,
        elevation_cut_deg=tractor_options.elevation_cut_deg,
        ignore_nyquist_zone=tractor_options.ignore_nyquist_zone,
        pad_timesteps=pad_timesteps,
        plot_dir=plot_dir,
        max_plots=tractor_options.number_of_plots,
        antenna_names=_get_antenna_names(open_ms_tables.antenna_table),
        antenna_positions_m=open_ms_tables.antenna_table.getcol("POSITION"),
        beam_delay_s=beam_delay_s,
        max_timesteps=max_timesteps,
    )


def tukey_tractor(
    ms_path: Path,
    tukey_tractor_options: TukeyTractorOptions,
) -> TukeyTractorResults:
    """Iterate row-wise over a specified measurement set and
    apply a tukey taper operation to the delay data. Iteration
    is performed based on a chunk size, indicating the number
    of rows to read in at a time.

    Full description of options are outlined in `TukeyTaperOptions`.

    Args:
        ms_path (Path): The MS to be modified.
        tukey_tractor_options (TukeyTractorOptions): The settings to use during the taper, and measurement set to apply them to.

    Returns:
        TukeyTractorResults: Representative information of the tapering process
    """
    log_jolly_roger_version()
    log_dataclass_attributes(
        to_log=tukey_tractor_options, class_name="TukeyTaperOptions"
    )

    if (
        not tukey_tractor_options.auto_size
        and tukey_tractor_options.nth_sidelobe_null is not None
    ):
        logger.warning(
            "nth_sidelobe_null is only used in auto_size mode. Since auto_size is False, nth_sidelobe_null will be ignored."
        )
        tukey_tractor_options = tukey_tractor_options.with_options(
            nth_sidelobe_null=None,  # type: ignore[arg-type]
        )

    setup = prepare_tractor(ms_path=ms_path, tractor_options=tukey_tractor_options)
    open_ms_tables = setup.open_ms_tables
    w_delays_list = setup.w_delays_list

    if tukey_tractor_options.auto_size:
        tukey_tractor_options = _set_auto_taper_widths(
            open_ms_tables=open_ms_tables, tukey_tractor_options=tukey_tractor_options
        )

    kernel_summary = report_tukey_kernel(
        open_ms_tables=open_ms_tables, tukey_tractor_options=tukey_tractor_options
    )

    line_impacts = report_line_impact(
        open_ms_tables=open_ms_tables,
        tukey_tractor_options=tukey_tractor_options,
        w_delays_list=w_delays_list,
        kernel_summary=kernel_summary,
        beam_delay_s=setup.beam_delay_s,
    )
    widths_message = describe_object_widths(w_delays_list, setup.beam_delay_s)
    logger.info(widths_message)

    before_flags = (
        read_baseline_flags(
            open_ms_tables,
            get_plot_baselines(open_ms_tables, tukey_tractor_options.number_of_plots),
        )
        if tukey_tractor_options.make_plots
        else None
    )
    rate_filter: RateFilterRun | None = None
    if not tukey_tractor_options.dry_run:
        if tukey_tractor_options.rate_filter:
            rate_filter = make_tukey_rate_filter(
                open_ms_tables=open_ms_tables,
                tukey_tractor_options=tukey_tractor_options,
                w_delays_list=w_delays_list,
                beam_delay_s=setup.beam_delay_s,
            )
        partial_compute_func = partial(
            compute_tukey_multi_taper,
            tukey_tractor_options=tukey_tractor_options,
            w_delays_list=w_delays_list,
            beam_delay_s=setup.beam_delay_s,
        )
        run_tractor_chunks(
            setup=setup,
            chunk_func=partial_compute_func,
            tractor_options=tukey_tractor_options,
            rate_filter=rate_filter,
        )
        if rate_filter is not None:
            rate_message = describe_rate_filter(rate_filter)
            logger.info(rate_message)

    plot_paths: list[Path] | None
    if tukey_tractor_options.make_plots:
        plot_paths = make_plot_results(
            open_ms_tables=open_ms_tables,
            data_column=tukey_tractor_options.data_column,
            output_column=tukey_tractor_options.output_column,
            w_delays=w_delays_list,
            outer_width_ns=tukey_tractor_options.outer_width_ns,
            max_baselines=tukey_tractor_options.number_of_plots,
            delay_rate=tukey_tractor_options.rate_filter,
            before_flags=before_flags,
            beam_delay_s=setup.beam_delay_s,
        )

        logger.info(f"Made {len(plot_paths)} output plots")
    else:
        plot_paths = None

    if not tukey_tractor_options.dry_run:
        add_history(
            ms_path=open_ms_tables.ms_path,
            messages=[
                describe_tukey_kernel(kernel_summary),
                widths_message,
                *(
                    describe_line_impact(name, summary)
                    for name, summary in line_impacts.items()
                ),
                *([rate_message] if rate_filter is not None else []),
            ],
            origin="jolly_tractor tukey",
            app_params=dataclass_to_app_params(tukey_tractor_options),
        )

    return TukeyTractorResults(
        ms_path=open_ms_tables.ms_path,
        output_column=tukey_tractor_options.output_column,
        output_plots=plot_paths,
        kernel_summary=kernel_summary,
        line_impacts=line_impacts,
    )


@dataclass
class TractorSetup:
    """Everything a tractor needs before it walks the measurement set"""

    open_ms_tables: OpenMSTables
    """Open handles to the measurement set and its sub-tables"""
    w_delays_list: list[WDelays]
    """The delays of each object to null"""
    weight_columns: Sequence[str] | None
    """WEIGHT-like columns to read and rescale, if any"""
    write_back_required: bool
    """Whether every chunk has to be written, e.g. a new and empty output column"""
    dish_diameter_m: float | None = None
    """The dish diameter, in m, from --dish-diameter-m or the largest DISH_DIAMETER. None if unknown."""
    beam_delay_s: float = 0.0
    """Spread in delay of an object seen through the primary beam, D / c, added to each object's half-width. Zero if the dish diameter is unknown."""


def prepare_tractor(ms_path: Path, tractor_options: TractorOptions) -> TractorSetup:
    """Open the measurement set, prepare the output column and predict the delay
    of each object to null. Shared by every tractor.

    Args:
        ms_path (Path): The measurement set to process
        tractor_options (TractorOptions): The shared tractor options

    Returns:
        TractorSetup: Open tables, object delays and write-back settings
    """
    # acquire all the tables necessary to get unit information and data from
    open_ms_tables = get_open_ms_tables(
        ms_path=ms_path,
        read_only=False,
        dish_diameter_m=tractor_options.dish_diameter_m,
    )

    weight_columns: Sequence[str] | None = select_weight_columns(
        ms_path=ms_path, weight_column=tractor_options.weight_column
    )

    # Predict the delays first: this checks the phase direction against the UVW
    # column, so a mismatch fails before the measurement set is changed.
    # Calculate the guard field region used to derieve the appropriate delay window
    radial_fov: u.Quantity | None = None
    if tractor_options.guard_field:
        if open_ms_tables.nominal_fov is None:
            msg = (
                "Guarding the field needs the field-of-view, but the measurement set "
                "has no valid DISH_DIAMETER. Set --dish-diameter-m, or turn the guard "
                "off with --no-guard-field."
            )
            raise ValueError(msg)
        radial_fov = beam_fraction_to_radius(
            fraction=tractor_options.guard_field_fraction,
            field_of_view=open_ms_tables.nominal_fov,
        )

    # Generate the delay for all baselines and time steps. Reuse the already-open
    # tables so the MS is not opened a second time.
    w_delays_list = get_object_delay_from_tables(
        open_ms_tables=open_ms_tables,
        phase_dir=open_ms_tables.phase_dir,
        object_name=tractor_options.target_objects,
        reverse_baselines=tractor_options.reverse_baselines,
        flip_uvw_sign=tractor_options.flip_uvw_sign,
        phase_dir_tolerance_m=tractor_options.phase_dir_tolerance_m,
        radial_fov=radial_fov,
        object_radii=None
        if tractor_options.object_radius_deg is None
        else [radius * u.deg for radius in tractor_options.object_radius_deg],
    )
    assert all(len(w_delays.w_delays.shape) == 2 for w_delays in w_delays_list), (
        "Sanity check failed, incorrect dimensionality returned"
    )

    write_back_required: bool = True
    if not tractor_options.dry_run:
        # Data will need to be written back to the MS after each chunk if the
        # output column has not data
        write_back_required = add_output_column(
            tab=open_ms_tables.main_table,
            output_column=tractor_options.output_column,
            data_column=tractor_options.data_column,
            overwrite=tractor_options.overwrite,
            copy_column_data=tractor_options.copy_column_data,
        )

    dish_diameter_m = get_dish_diameter(
        open_ms_tables.antenna_table, tractor_options.dish_diameter_m
    )
    beam_delay_s = 0.0
    if dish_diameter_m is None:
        logger.warning(
            "The dish diameter is unknown, so each object's width in delay leaves out "
            "the spread from the primary beam (D/c) and may be too narrow. Set "
            "--dish-diameter-m."
        )
    else:
        beam_delay_s = dish_diameter_m / speed_of_light.to_value("m/s")

    return TractorSetup(
        open_ms_tables=open_ms_tables,
        w_delays_list=w_delays_list,
        weight_columns=weight_columns,
        write_back_required=write_back_required,
        dish_diameter_m=dish_diameter_m,
        beam_delay_s=beam_delay_s,
    )


def write_row_updates(
    open_ms_tables: OpenMSTables,
    updates: list[RowUpdate],
    output_column: str,
) -> None:
    """Write rows recovered by delay-rate filtering

    Args:
        open_ms_tables (OpenMSTables): The open measurement set
        updates (list[RowUpdate]): The recovered rows
        output_column (str): The column the modified visibilities are written to
    """
    for update in updates:
        selected = open_ms_tables.main_table.selectrows(update.rows.tolist())
        try:
            selected.putcol(columnname=output_column, value=update.data)
            selected.putcol(columnname="FLAG", value=update.flags)
            for name, weights in (update.weights or {}).items():
                selected.putcol(columnname=name, value=weights)
        finally:
            selected.close()


def run_tractor_chunks(
    setup: TractorSetup,
    chunk_func: Callable[[DataChunk], TaperedChunkResult],
    tractor_options: TractorOptions,
    rate_filter: RateFilterRun | None = None,
) -> None:
    """Read the measurement set in chunks of rows, pass each chunk to
    ``chunk_func``, and write the results back. Shared by every tractor:
    ``chunk_func`` decides how the data are modified.

    Args:
        setup (TractorSetup): Open tables and write-back settings from ``prepare_tractor``
        chunk_func (Callable[[DataChunk], TaperedChunkResult]): Modifies one chunk of rows
        tractor_options (TractorOptions): The shared tractor options
        rate_filter (RateFilterRun | None, optional): Delay-rate filtering fed each result's ``rate_payload``. Defaults to None.
    """
    open_ms_tables = setup.open_ms_tables
    weight_columns = setup.weight_columns
    write_back_required = setup.write_back_required

    pool: None | ThreadPoolExecutor = None
    if tractor_options.max_workers > 1:
        logger.info(
            f"Starting {tractor_options.max_workers} compute workers. Be mindful of {tractor_options.chunk_size=}"
        )
        pool = ThreadPoolExecutor(max_workers=tractor_options.max_workers)

    logger.info(f"Incremental data flushes {write_back_required=}")
    start = time()
    total_tukey_time_s = 0.0
    with tqdm(total=len(open_ms_tables.main_table), desc="Rows") as pbar:
        for data_chunk_tuple in get_multiple_data_chunks(
            open_ms_tables=open_ms_tables,
            chunk_size=tractor_options.chunk_size,
            data_column=tractor_options.data_column,
            number_of_chunks=tractor_options.max_workers,
            weight_columns=weight_columns,
        ):
            start_tukey = time()
            taper_data_and_flags: list[TaperedChunkResult] = []
            if len(data_chunk_tuple) == 1:
                taper_results = chunk_func(data_chunk_tuple[0])
                taper_data_and_flags = [taper_results]
            else:
                assert pool is not None, f"{pool=}, and should not be None"
                # This creates an iterator that will return objects as they are completed,
                # but breaks timing stats. Not a clear increase of throughput in (brief) testing
                # taper_data_and_flags = pool.map(chunk_func, data_chunk_tuple)

                # The list collects all results in order.
                taper_data_and_flags = list(pool.map(chunk_func, data_chunk_tuple))

            end_tukey = time()
            total_tukey_time_s += end_tukey - start_tukey

            # Iterate over the result set in a serial manner. Note that depending on
            # how the .map is called in max_workers>1 case this could be a generator
            # for taper_data_chunk, flags_to_apply in taper_data_and_flags:
            taper_chunk_result: TaperedChunkResult
            for taper_chunk_result in taper_data_and_flags:
                write_back_results(
                    open_ms_tables=open_ms_tables,
                    taper_chunk_result=taper_chunk_result,
                    tukey_tractor_options=tractor_options,
                    write_back_required=write_back_required,
                    pbar=pbar,
                )
                if (
                    rate_filter is not None
                    and taper_chunk_result.rate_payload is not None
                ):
                    write_row_updates(
                        open_ms_tables=open_ms_tables,
                        updates=update_rate_filter(
                            rate_filter, taper_chunk_result.rate_payload
                        ),
                        output_column=tractor_options.output_column,
                    )

        if rate_filter is not None:
            write_row_updates(
                open_ms_tables=open_ms_tables,
                updates=flush_rate_filter(rate_filter),
                output_column=tractor_options.output_column,
            )

    stop = time()
    runtime_s = stop - start
    assert data_chunk_tuple[-1] is not None, "data_chunk is not formed correctly"
    logger.info(
        f"Tapered {len(tractor_options.target_objects)} targets over {len(open_ms_tables.main_table)} rows by {len(data_chunk_tuple[-1].freq_chan)} chans in {runtime_s:0.2f}s"
    )

    logger.info(
        f"Nulling time: {total_tukey_time_s:0.2f}s, reading/writing: {runtime_s - total_tukey_time_s:0.2f}s"
    )
    if tractor_options.max_workers > 1:
        logger.info(
            f"Used {tractor_options.max_workers} workers with a {tractor_options.chunk_size} chunk size"
        )

    if isinstance(pool, ThreadPoolExecutor):
        logger.info("Closing thread pool...")
        pool.shutdown()


def get_parser() -> ArgumentParser:
    """Create the CLI argument parser

    Returns:
        ArgumentParser: Constructed argument parser
    """
    parser = ArgumentParser(
        description="Run the Jolly Roger Tractor",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="mode")

    tukey_parser = subparsers.add_parser(
        name="tukey",
        help="Perform a simple Tukey taper across delay-time data",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    tukey_parser.add_argument(
        "ms_path",
        type=Path,
        help="The measurement set to process with the Tukey tractor",
    )
    tukey_parser = add_options_to_parser(
        parser=tukey_parser,
        options_class=TukeyTractorOptions,
    )

    # Imported here as jolly_roger.deconvolve builds on this module
    from jolly_roger.deconvolve import CleanTractorOptions  # noqa: PLC0415

    clean_parser = subparsers.add_parser(
        name="clean",
        help="Remove objects outside the field by CLEAN in delay (needs jolly-roger[clean])",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    clean_parser.add_argument(
        "ms_path",
        type=Path,
        help="The measurement set to process with delay CLEAN",
    )
    clean_parser = add_options_to_parser(
        parser=clean_parser,
        options_class=CleanTractorOptions,
    )

    return parser


def cli() -> None:
    """Command line interface for the Jolly Roger Tractor."""
    mpl.use("Agg")
    parser = get_parser()
    args = parser.parse_args()

    if args.mode == "tukey":
        tukey_tractor_options = create_options_from_parser(
            parser_namespace=args,
            options_class=TukeyTractorOptions,
        )

        tukey_tractor(ms_path=args.ms_path, tukey_tractor_options=tukey_tractor_options)
    elif args.mode == "clean":
        from jolly_roger.deconvolve import (  # noqa: PLC0415
            CleanTractorOptions,
            clean_tractor,
        )

        clean_tractor_options = create_options_from_parser(
            parser_namespace=args,
            options_class=CleanTractorOptions,
        )
        clean_tractor(ms_path=args.ms_path, clean_tractor_options=clean_tractor_options)
    else:
        parser.print_help()


if __name__ == "__main__":
    cli()
