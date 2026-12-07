"""Support ``python -m zcache_flux`` using the public console interface."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
