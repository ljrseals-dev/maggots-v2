from pathlib import Path
import json

def load_config(path):
    file=Path(path).expanduser().resolve()
    if not file.is_file():
        raise FileNotFoundError(file)
    suffix=file.suffix.lower()
    if suffix==".json":
        value=json.loads(file.read_text(encoding="utf-8"))
    elif suffix==".toml":
        try:
            import tomllib
        except ImportError as exc:
            raise RuntimeError("TOML loading requires Python 3.11 or newer") from exc
        with file.open("rb") as stream:
            value=tomllib.load(stream)
    else:
        raise ValueError("configuration format must be TOML or JSON")
    if not isinstance(value,dict):
        raise ValueError("configuration root must be an object")
    return value
