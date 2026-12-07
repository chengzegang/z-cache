"""Allow ``python -m zcache_dit`` as well as the installed CLI."""

from .cli import main

raise SystemExit(main())
