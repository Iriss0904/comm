"""The data-backed Joint13 loader tests stay in the private data environment.

The public repository intentionally carries no 24k waveform cohort, frozen
manifest, or cache.  The synthetic unit tests beside this file still exercise
the model and mask interface without those artifacts.
"""
