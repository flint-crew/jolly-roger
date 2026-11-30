# Delay CLEAN

`jolly_tractor clean` removes bright objects outside the field by CLEAN in delay, as an alternative to the notch. It needs the optional `rm-lite` dependency: `pip install 'jolly-roger[clean]'`.

```bash
jolly_tractor clean my.ms --target-objects sun --output-column CORRECTED_DATA
```

## Example

The example below runs `clean` on the same 30 minutes of an ASKAP EMU observation as the [notch example](nulling_example.ipynb). The figures are made from the data each time the documentation is built.

```{toctree}
:maxdepth: 1

clean_example.ipynb
```

## How it works

- Each visibility spectrum is transformed to delay with an FFT. The delay spread function (the delay spectrum of a point source) is the FFT of the channel weights, so flagged channels are accounted for exactly.
- A Hogbom CLEAN (`rm_lite.utils.clean.minor_loop_batch`) runs over the whole delay axis. Its mask starts at the brightest emission and grows into connected emission above the noise, so the object's size, structure and spectrum need not be known.
- CLEAN runs in rm-lite's compiled loop over batches of spectra that share a flag pattern, so `--max-workers` threads scale. The mask regrows when the peak falls to `cycle_factor` (0.3) of its value at the last regrowth.
- Only components within each object's delay band, and outside the field's delay range, are subtracted. Other emission, such as other sources or RFI outside the field, is left as it is. The subtracted model is evaluated in every channel, including flagged ones.
- Each object's band is its predicted delay ± (the extent of its disc + D/c + 3/bandwidth):
  - The disc's extent is θ·|(u, v)|/c, with θ the object's angular radius and (u, v) toward the object.
  - D/c covers the spread an object picks up from the frequency-dependent primary beam, seen through its sidelobes. D is the dish diameter: `--dish-diameter-m`, else the largest DISH_DIAMETER. On ASKAP data the Sun's spread is mostly this, ±40 ns, rather than its disc.
  - The last term covers CLEAN's spread of an object between delay samples.
- Each object's radius is set with `--object-radius-deg`, one per `--target-objects` entry, in the same order. By default the Sun is 0.5° (the radio Sun, including the quiet-Sun corona near 1 GHz), the Moon 0.27°, and any other object a point. From Python, set `object_radius_deg` on `CleanTractorOptions`, or pass `object_radii` to `get_object_delay_from_tables`.
- Rows where an object's band meets the field's delay range are flagged, because there the object and field cannot be separated.
- The noise sets the CLEAN mask and threshold. Unless it is given, it is estimated from each spectrum by `estimate_visibility_noise`: each long run of unflagged channels is windowed and transformed to delay, and a low quantile of the delay amplitudes is compared with the Rayleigh distribution of noise. Emission only raises the estimate, so it errs high (by about 20% next to an object 10^4 times brighter than the noise).
- Only rows where an object in `--target-objects` is above the elevation cut are cleaned. The field's delay range on each baseline is `--field-delay-ns` plus the guard band, which is sized from the field of view. The guard band is on by default for both `tukey` and `clean`; `--no-guard-field` turns it off.
- The run is summarised in the log and the measurement set's HISTORY table:
  - each object's radius, and how many spectra were cleaned and rows flagged;
  - the effect on spectral lines (below);
  - the residual left at the band edges compared with mid-band.

## Spectral lines

A narrow spectral line in the field spreads over all delays. It loses the part of that spread that is subtracted. Take a Gaussian line of peak S and FWHM δν, a noise σ per channel, N channels of width Δν, and κ = √(π / 4 ln 2) = 1.06:

- **Below the CLEAN mask the line is untouched.** CLEAN only reaches a line once its delay spectrum, κ S n / N for a line n channels wide, exceeds the mask, `--mask-sigma` times σ/√N. That happens when S/σ > `mask_sigma`·√N/(κ n), which is about 80/n for 288 channels.
- **Brighter lines lose the part of their delay spread inside an object's band** of half-width W at delay τ: a fraction κ δν 2W exp(−(π δν τ)² / 4 ln 2) of the peak, or 2W Δν for a line narrower than a channel. This is the same as for the notch (see [Delay nulling](nulling.md)), and is reported for each object, from the geometry of each baseline.
- **Subtracting everything outside the field, as `clean` did before, removes most of a bright line:** erfc(π δν τ_f / 2√ln 2), or 1 − 2 τ_f Δν for a line narrower than a channel, with τ_f the field's half-width. That is up to 94% for ±30 ns and 1 MHz channels.
- **`--protect-mhz LOW HIGH [LOW HIGH ...]` leaves known lines out of CLEAN altogether.** Those frequency ranges get zero weight, so lines there lose nothing, while the objects are still subtracted from them.
- **The rate step is safe for lines.** A line from the field is steady in time, so it is at the field's fringe rate.

## Recovering flagged rows with fringe-rate CLEAN

`jolly_tractor clean --rate-filter` recovers rows that `clean` flags because the object reaches the field in delay, provided the object is separated from the field in fringe rate. Runs of flagged rows are collected into segments as for the notch's [delay-rate filtering](nulling.md).

- Each channel and polarisation of a segment is CLEANed along time, from the delay-cleaned rows. The response is the FFT of that channel's time weights, so flags are accounted for exactly.
- Only components in each object's predicted fringe-rate band are subtracted, widened by up to 8/T (T is the segment length) but never into the field's. This step leaves everything else as it is, and weights are not changed.
- A segment is not filtered if an object is within 4/T of the field in fringe rate, and no row is recovered if CLEAN does not converge in any channel.
- `--rate-filter-max-timesteps` caps the length of a segment to limit memory, as for the notch. Segments it makes too short are not filtered.

### Effect on the field in recovered rows

Recovered rows have already been through the delay CLEAN, and the rate step does not undo it. In these rows the object's delay band sits against the field's delay range, and CLEAN cannot fully tell the two apart there. Some of what it places in the band belongs to the field, and is subtracted along with the object.

The field's total flux is almost unchanged, but its spectrum picks up errors from channel to channel. To measure this, a source about ten times brighter than the field was added at the phase centre of the 2 h of ak01–ak04, and each method was run with and without it:

| | mean flux | error mid-band | error in the 16 channels at each end |
|---|---|---|---|
| `clean --rate-filter` | 0.1% low | 2.8% | 10.5% |
| `tukey --rate-filter` | 0.2% low | 0.3% | 1.5% |

The errors are for each channel, after averaging the recovered rows over time, as a fraction of the added source. They do not shrink in step with the source: for one as bright as the field, `clean` gave 7% and 26%, where the noise left in that average is 5%.

In return, `clean --rate-filter` takes out more of the object. In the same test it left about ten times less of the Sun's power at its predicted delays and fringe rates than `tukey --rate-filter` did. If the field's spectrum on short baselines matters more to you than what is left of the object, use `tukey --rate-filter`, or run `clean` without `--rate-filter` and keep these rows flagged.

These figures come from a single 36 m baseline, where the Sun and the field are hardest to separate. Longer baselines have fewer rows of this kind. The test is run each time the documentation is built:

```{toctree}
:maxdepth: 1

field_injection_example.ipynb
```

## Performance

CLEAN costs about 15 times the notch. Throughput in spectra (one row and polarisation) per second, for 288 channels with two bright objects outside the field, on 4 cores:

| | 1 worker | 2 workers | 4 workers |
|---|---|---|---|
| `clean` | 2280–2470 | 4350–4420 | 6720–6870 |
| `tukey` | 37,000–45,000 | 62,000–70,000 | 94,000–118,000 |

- Use `--max-workers` up to the number of cores. Chunk size does not change throughput, so set `--chunk-size` for memory; there must be at least `--max-workers` chunks for the workers to be used.
- Cost grows in proportion to the number of channels: 850 spectra per second at 2592 channels on 4 workers.
- For a measurement set the size of the bundled test set (2000 rows) reading and writing dominate, and `clean` and `tukey` both take 7–9 s.

Settings that trade quality for speed, with the residual (cleaned minus true, over the noise) on the same data, 4 workers:

| setting | spectra/s | residual |
|---|---|---|
| defaults (`gain=0.3`, `cycle_factor=0.3`) | 2850 | 0.38 |
| `gain=0.1` | 2650 | 0.39 |
| `cycle_factor=0.1` | 3080 | 0.38 |
| `oversample=2` | 3900 | 0.61 |
| `--threshold-sigma 5 --mask-sigma 8` | 2920 | 0.52 |
| `tukey` (for comparison) | 27,000 | 10.2 |

`gain`, `cycle_factor` and `oversample` are set through `DelayCleanOptions` in Python. `cycle_factor=0.1` is a little faster, but under a protected line it leaves more of a bright resolved object in the worst cases: the 90th percentile error at the line is 33 times the noise rather than 26.

### Fringe-rate CLEAN

`--rate-filter` CLEANs every channel and polarisation of a segment in one batch, each with its own time weights, spread over numba's threads. It runs on the main thread after each chunk's workers have finished, so it uses the cores even with `--max-workers 1`. On 2 h of ak01–ak04 (784 rows, 288 channels, 4 polarisations, one 711-row segment), on 4 cores:

| | total | delay CLEAN | fringe-rate CLEAN |
|---|---|---|---|
| `clean` | 11 s | 3.6 s | |
| `clean --rate-filter` | 13 s | 3.6 s | 1.9 s |
| `tukey --rate-filter` (for comparison) | 9 s | 0.1 s | 0.5 s |

About 7.5 s of each total is fixed setup: predicting the objects' delays and loading. On the same segment, `oversample=2` makes the fringe-rate CLEAN 1.7 times faster and `gain=0.5` 1.1 times faster. They change the recovered rows by 0.7 and 0.45 times the noise (median). They are set through the `options` of `rate_clean_segment`.

## Python interface

`delay_clean_spectrum` works on one spectrum, `delay_clean_spectra` on a stack of spectra that share their channel weights, `compute_delay_clean` on a `DataChunk`, and `compute_clean_tractor` on a `DataChunk` with the objects' predicted delays, as passed to `run_tractor_chunks` by `clean_tractor`.

The options are listed with the other `jolly_tractor` subcommands in the CLI section of [Delay nulling](nulling.md).
