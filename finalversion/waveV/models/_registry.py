from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def build_model(model_id, **kwargs):
    if isinstance(model_id, int):
        model_key = f"{model_id:02d}"
    else:
        model_key = str(model_id).zfill(2)

    module_path = Path(__file__).resolve().parent / f"{model_key}.py"
    if not module_path.exists():
        raise FileNotFoundError(f"Model file not found: {module_path}")

    spec = spec_from_file_location(f"finalversion.waveV.models.model_{model_key}", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load model spec: {module_path}")

    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "build_model"):
        raise AttributeError(f"Model module does not define build_model: {model_key}")
    return module.build_model(int(model_key), **kwargs)
