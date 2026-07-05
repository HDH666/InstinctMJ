"""Bigdog260119 source-task termination terms."""

from __future__ import annotations

import torch
from mjlab.sensor import ContactSensor


def base_contact(env, sensor_name: str, threshold: float = 1.0) -> torch.Tensor:
    """Terminate when source `terminate_after_contacts_on=["base"]` contacts terrain."""
    contact_sensor: ContactSensor = env.scene[sensor_name]
    force_history = contact_sensor.data.force_history
    if force_history is not None:
        force_norm = torch.max(torch.linalg.vector_norm(force_history, dim=-1), dim=2)[0]
    else:
        force = contact_sensor.data.force
        assert force is not None
        force_norm = torch.linalg.vector_norm(force, dim=-1)
    return torch.any(force_norm > threshold, dim=1)
