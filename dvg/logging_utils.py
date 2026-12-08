"""Optional Weights & Biases and local JSONL metric logging."""

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, TextIO


def _sanitize_json(value: Any) -> Any:
    """Convert values to strict JSON primitives, mapping non-finite floats to null."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item") and getattr(value, "ndim", 0) == 0:
        return _sanitize_json(value.item())
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return str(value)


class RunLogger:
    """Optional W&B and JSONL logger that acts as a no-op when both are unset."""

    def __init__(
        self,
        enabled: bool,
        project: str,
        config: Dict[str, Any],
        name: str,
        entity: Optional[str] = None,
        define_rl_metrics: bool = True,
        log_file: Optional[str] = None,
    ) -> None:
        self.enabled = enabled
        self._wandb = None
        self._file: Optional[TextIO] = None

        if log_file:
            path = Path(log_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("w", encoding="utf-8")
            header = _sanitize_json({"type": "config", "name": name, "config": config})
            self._file.write(json.dumps(header, allow_nan=False) + "\n")
            self._file.flush()

        if not enabled:
            return

        import wandb

        self._wandb = wandb
        wandb.init(project=project, entity=entity, config=config, name=name)
        if define_rl_metrics:
            wandb.define_metric("losses/*", step_metric="losses/step")
            wandb.define_metric("charts/*", step_metric="charts/step")
            wandb.define_metric("world_model/*", step_metric="world_model/step")
            wandb.define_metric("exploration/*", step_metric="exploration/step")
            wandb.define_metric("eval/*", step_metric="eval/step")

    def log(
        self,
        metrics: Dict[str, Any],
        step: Optional[int] = None,
        commit: bool = True,
    ) -> None:
        """Write scalar metrics to the JSONL file and/or W&B when enabled."""
        if self._file is not None and metrics:
            record = dict(metrics)
            if step is not None and "step" not in record:
                record["step"] = step
            self._file.write(json.dumps(_sanitize_json(record), allow_nan=False) + "\n")
            self._file.flush()

        if not self.enabled or self._wandb is None:
            return
        if step is None:
            self._wandb.log(metrics, commit=commit)
        else:
            self._wandb.log(metrics, step=step, commit=commit)

    def finish(self) -> None:
        """Close the JSONL file and W&B run if active."""
        if self._file is not None:
            self._file.close()
            self._file = None
        if self.enabled and self._wandb is not None:
            self._wandb.finish()
