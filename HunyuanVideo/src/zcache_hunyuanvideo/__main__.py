# SPDX-License-Identifier: MIT
"""Support ``python -m zcache_hunyuanvideo`` without eager GPU imports."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
