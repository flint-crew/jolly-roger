from __future__ import annotations

from argparse import ArgumentParser

import pytest
from capn_crunch import add_options_to_parser, create_options_from_parser
from pydantic import ValidationError

from jolly_roger.tractor import TractorOptions, TukeyTractorOptions


def test_tractor_options():

    default_options = TukeyTractorOptions()
    default_options_tweak = default_options.with_options(output_column="DATA")  # type: ignore[arg-type]

    assert default_options.output_column == "CORRECTED_DATA"
    assert default_options_tweak.output_column == "DATA"

    _ = TukeyTractorOptions(target_objects=("sun", "SgrA", "CygA"))

    with pytest.raises(ValidationError):
        _ = TukeyTractorOptions(target_objects=9000)

    with pytest.raises(ValidationError):
        _ = TukeyTractorOptions(data_column=True)


def test_tukey_options_keep_cli_fields():
    """Splitting the shared options out must not change the tukey CLI"""
    assert set(TukeyTractorOptions.model_fields) == {
        "target_objects",
        "object_radius_deg",
        "outer_width_ns",
        "tukey_width_ns",
        "data_column",
        "output_column",
        "copy_column_data",
        "dry_run",
        "make_plots",
        "number_of_plots",
        "overwrite",
        "chunk_size",
        "elevation_cut_deg",
        "ignore_nyquist_zone",
        "reverse_baselines",
        "flip_uvw_sign",
        "phase_dir_tolerance_m",
        "max_workers",
        "compare_to_field",
        "auto_size",
        "nth_sidelobe_null",
        "reweight",
        "weight_column",
        "guard_field",
        "flag_overlap",
        "dish_diameter_m",
        "guard_field_fraction",
        "object_minimum_flux",
        "peak_shift_search",
        "peak_shift_search_width_ns",
        "rate_filter",
        "rate_filter_max_timesteps",
    }
    assert set(TractorOptions.model_fields) < set(TukeyTractorOptions.model_fields)
    assert "outer_width_ns" not in TractorOptions.model_fields


def test_field_is_guarded_by_default():
    assert TukeyTractorOptions().guard_field
    assert not TukeyTractorOptions(guard_field=False).guard_field


def test_guard_field_flags():
    """Booleans have a --name / --no-name pair of flags"""
    parser = add_options_to_parser(
        parser=ArgumentParser(), options_class=TukeyTractorOptions
    )

    def parse(*flags: str) -> TukeyTractorOptions:
        return create_options_from_parser(
            parser.parse_args(list(flags)), options_class=TukeyTractorOptions
        )

    assert parse().guard_field
    assert parse("--guard-field").guard_field
    assert not parse("--no-guard-field").guard_field


def test_rate_filter_flags():
    parser = add_options_to_parser(
        parser=ArgumentParser(), options_class=TukeyTractorOptions
    )

    assert not parser.parse_args([]).rate_filter
    options = create_options_from_parser(
        parser.parse_args(["--rate-filter"]),
        options_class=TukeyTractorOptions,
    )
    assert options.rate_filter


def test_rate_filter_max_timesteps_flag():
    parser = add_options_to_parser(
        parser=ArgumentParser(), options_class=TukeyTractorOptions
    )

    def parse(*flags: str) -> TukeyTractorOptions:
        return create_options_from_parser(
            parser.parse_args(list(flags)), options_class=TukeyTractorOptions
        )

    assert parse().rate_filter_max_timesteps is None
    assert parse("--rate-filter-max-timesteps", "300").rate_filter_max_timesteps == 300
    with pytest.raises(ValidationError):
        parse("--rate-filter-max-timesteps", "0")
