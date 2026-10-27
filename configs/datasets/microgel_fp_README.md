# Microgel fingerprint-region study dataset variants

The 14 microgel spectra variants partition into 7 preprocessing states × 2 spectral regions.

## States

- `raw`: no preprocessing applied to the raw spectrum
- `rb`: rubber-band baseline correction
- `lf`: Lieber-fit (linear fit) baseline correction
- `mm_lf`: min-max normalization followed by Lieber-fit baseline correction
- `mm_rb`: min-max normalization followed by rubber-band baseline correction
- `snv_lf`: standard normal variate (SNV) normalization followed by Lieber-fit baseline
- `snv_rb`: SNV followed by rubber-band baseline

## Spectral regions

- `global`: full spectrum 100–3425 cm⁻¹ (11084 features)
- `fingerprint`: fingerprint region 800–1850 cm⁻¹ (~3500 features)

## Dataset IDs

14 combinations: `microgel_size_<state>_<region>` (e.g., `microgel_size_raw_fingerprint`,
`microgel_size_snv_rb_global`).

All are regression tasks (predict DLS diameter from Raman spectra), 235 samples, 1 target each.

## Purpose

These explicit, aligned pairs allow measurement of:
- the fingerprint-region effect (fingerprint vs global, matched pairs)
- preprocessing × fingerprint interaction (does our recipes amplify or wash out the fingerprint advantage)
- how our recipes-on-raw compare to the provider's own preprocessing variants
