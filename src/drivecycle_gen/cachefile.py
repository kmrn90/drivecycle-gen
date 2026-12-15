"""JSON cache files that survive an interrupted run."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def read_json_cache(path: Path | str) -> Any | None:
    """Parsed content of a cache file, or None when it is missing or cannot be read.

    A file that does not parse (cut short by an interrupted run, a full disk) is removed, so the caller
    fetches the data again instead of failing on every later call until someone deletes it by hand.
    """
    path = Path(path)
    try:
        return json.loads(path.read_text())
    except ValueError:  # json.JSONDecodeError and UnicodeDecodeError
        try:
            path.unlink()
        except OSError:
            pass
        return None
    except OSError:
        return None


def write_json_cache(path: Path | str, data: Any, **dumps_kwargs: Any) -> None:
    """Write a cache file through a temporary file in the same folder.

    The file appears under its final name only once it is complete, so neither an interrupted run nor
    another process reading at the same moment ever sees half of it.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, **dumps_kwargs)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
