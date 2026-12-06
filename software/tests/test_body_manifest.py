from __future__ import annotations

from pathlib import Path

import pytest

from kiku_core.body import (
    ActuatorKind,
    ActuatorSpec,
    BodyManifest,
    PhysicalRiskLevel,
    SensorKind,
    SensorSpec,
    desktop_head_v1_manifest,
    mobile_manipulator_manifest,
)
from kiku_core.control import ControlPlane
from kiku_core.engine import KikuDialogEngine, MockLLMProvider
from kiku_core.memory import MemoryStore
from kiku_core.models import Audience, PresenceMode, SpeakerRole


def test_desktop_head_and_mobile_manipulator_hot_swap_keeps_static_system_identical(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "kiku.db")
    cp = ControlPlane()
    head = desktop_head_v1_manifest()
    rover = mobile_manipulator_manifest()
    engine = KikuDialogEngine(store=store, control=cp, provider=MockLLMProvider(), body=head)

    r1 = engine.handle_turn("Привет", speaker_role=SpeakerRole.OWNER)
    assert r1.context is not None
    assert "Камер: 1" in r1.context.dynamic_tail
    assert "look_at" in r1.context.dynamic_tail
    assert "move_to_zone" not in r1.context.dynamic_tail
    static_head = r1.context.static_system

    # Hot-swap to dual-camera wheeled body with manipulator arm: zero breakage, static prefix unchanged
    engine.attach_body(rover)
    r2 = engine.handle_turn("Привет", speaker_role=SpeakerRole.OWNER)
    assert r2.context is not None
    assert r2.context.static_system == static_head
    assert "Камер: 2" in r2.context.dynamic_tail
    assert "move_to_zone" in r2.context.dynamic_tail
    assert "grasp_object" in r2.context.dynamic_tail
    assert "Подтверждение владельца:" in r2.context.dynamic_tail
    assert "<untrusted_vision_text>" in r2.context.dynamic_tail
    store.close()


def test_guest_and_off_modes_strip_locomotion_and_manipulator_intents() -> None:
    rover = mobile_manipulator_manifest()

    owner_intents = rover.exposed_intents(presence_mode=PresenceMode.DUTY, audience=Audience.OWNER)
    assert "move_to_zone" in owner_intents
    assert "grasp_object" in owner_intents

    guest_intents = rover.exposed_intents(presence_mode=PresenceMode.DUTY, audience=Audience.GUEST)
    assert "look_at" in guest_intents
    assert "move_to_zone" not in guest_intents
    assert "grasp_object" not in guest_intents
    assert "reach_target" not in guest_intents

    off_intents = rover.exposed_intents(presence_mode=PresenceMode.OFF, audience=Audience.OWNER)
    assert off_intents == []


def test_unsafe_mobile_or_manipulator_manifest_fails_closed() -> None:
    # Wheels without local safety controller must be rejected
    bad_wheels = BodyManifest(
        body_id="bad-wheels",
        body_name="Опасная тележка",
        place_mask="home",
        actuators=(
            ActuatorSpec(
                actuator_id="wheels",
                kind=ActuatorKind.LOCOMOTION_WHEELS,
                high_level_intents=("move_to_zone",),
                risk_level=PhysicalRiskLevel.MOBILE_COLLISION,
                requires_local_safety_controller=False,
            ),
        ),
        emergency_stop_available=True,
    )
    with pytest.raises(ValueError, match="local safety controller"):
        bad_wheels.validate()

    # Manipulator without emergency stop must be rejected
    bad_arm = BodyManifest(
        body_id="bad-arm",
        body_name="Рука без стопа",
        place_mask="home",
        actuators=(
            ActuatorSpec(
                actuator_id="arm",
                kind=ActuatorKind.MANIPULATOR_ARM,
                high_level_intents=("grasp_object",),
                risk_level=PhysicalRiskLevel.PHYSICAL_MANIPULATION,
                requires_local_safety_controller=True,
            ),
        ),
        emergency_stop_available=False,
    )
    with pytest.raises(ValueError, match="emergency_stop_available"):
        bad_arm.validate()

    # Direct motor control from LLM must always be rejected
    bad_direct = BodyManifest(
        body_id="bad-direct",
        body_name="Прямой ШИМ",
        place_mask="home",
        sensors=(SensorSpec("cam1", SensorKind.CAMERA, "front", untrusted_text_source=True),),
        actuators=(
            ActuatorSpec(
                actuator_id="neck",
                kind=ActuatorKind.NECK,
                high_level_intents=("raw_pwm",),
                direct_motor_control_forbidden=False,
            ),
        ),
    )
    with pytest.raises(ValueError, match="direct motor control"):
        bad_direct.validate()
