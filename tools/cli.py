"""Helpers shared by the command-line entry points."""

import argparse


def str2bool(value):
    """argparse type for boolean flags.

    The built-in ``bool`` cannot be used as an argparse type: ``bool("False")``
    is ``True``, so ``--save_vis False`` used to enable the flag.  This function
    accepts the usual spellings and raises a clear error for anything else.

    >>> str2bool("False"), str2bool("yes"), str2bool("1")
    (False, True, True)
    """
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "t", "yes", "y", "on"):
        return True
    if text in ("0", "false", "f", "no", "n", "off", ""):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")
