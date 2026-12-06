from kiku_core.control import ControlPlane
from kiku_core.models import (
    Audience,
    InitiativeMode,
    InterceptAction,
    OperationalState,
    PresenceMode,
    SpeakerRole,
)


def test_defaults_and_owner_mode_switching():
    cp = ControlPlane()
    assert cp.presence_mode == PresenceMode.DUTY
    assert cp.initiative_mode == InitiativeMode.REACTIVE
    assert cp.audience == Audience.OWNER
    assert cp.operational_state == OperationalState.CALM
    assert cp.can_write(SpeakerRole.OWNER) is True

    res = cp.process_input("Кику, тишина", speaker_role=SpeakerRole.OWNER)
    assert res.action == InterceptAction.SWITCH_MODE
    assert cp.presence_mode == PresenceMode.SILENT
    assert cp.can_speak_proactively() is False


def test_off_and_guest_block_all_writes_and_protect_owner_controls():
    cp = ControlPlane()

    # Owner switches to guest mode
    res = cp.process_input("Кику, у нас гости", speaker_role=SpeakerRole.OWNER)
    assert res.action == InterceptAction.SWITCH_AUDIENCE
    assert cp.audience == Audience.GUEST
    assert cp.can_write(SpeakerRole.GUEST) is False
    assert cp.can_write(SpeakerRole.OWNER) is False
    assert cp.can_log_failure() is False

    # Guest cannot switch mode or trigger forget
    denied_mode = cp.process_input("Кику, выключись", speaker_role=SpeakerRole.GUEST)
    assert denied_mode.action == InterceptAction.DENIED
    assert cp.presence_mode == PresenceMode.DUTY

    denied_forget = cp.process_input("Кику, забудь про визор", speaker_role=SpeakerRole.GUEST)
    assert denied_forget.action == InterceptAction.DENIED

    # Inner circle can only write to inner_circle shelf, cannot switch modes or forget
    cp.set_audience(Audience.INNER_CIRCLE, actor=SpeakerRole.OWNER)
    assert cp.can_write(SpeakerRole.INNER_CIRCLE) is True
    assert cp.allowed_write_visibility(SpeakerRole.INNER_CIRCLE) == Audience.INNER_CIRCLE
    denied_ic = cp.process_input("Кику, забудь про визор", speaker_role=SpeakerRole.INNER_CIRCLE)
    assert denied_ic.action == InterceptAction.DENIED

    # Owner switches to OFF -> zero writes, zero proactive
    cp.set_presence_mode(PresenceMode.OFF, actor=SpeakerRole.OWNER)
    assert cp.can_write(SpeakerRole.OWNER) is False
    assert cp.can_log_failure() is False
    assert cp.can_speak_proactively() is False


def test_automation_can_only_lower_noise_never_raise():
    cp = ControlPlane()
    cp.set_presence_mode(PresenceMode.SILENT, actor=SpeakerRole.OWNER)
    # Automation trying to escalate SILENT -> DUTY must fail
    assert cp.try_lower_noise_by_automation(PresenceMode.DUTY) is False
    assert cp.presence_mode == PresenceMode.SILENT

    # Automation lowering DUTY -> SILENT (e.g. during a call) succeeds
    cp.set_presence_mode(PresenceMode.DUTY, actor=SpeakerRole.OWNER)
    assert cp.try_lower_noise_by_automation(PresenceMode.SILENT) is True
    assert cp.presence_mode == PresenceMode.SILENT


def test_reactive_vs_proactive_toggle():
    cp = ControlPlane()
    assert cp.can_speak_proactively() is False
    res = cp.process_input("Кику, проактивный режим", speaker_role=SpeakerRole.OWNER)
    assert res.action == InterceptAction.SWITCH_INITIATIVE
    assert cp.initiative_mode == InitiativeMode.PROACTIVE
    assert cp.can_speak_proactively() is True

    # In SILENT mode, even with PROACTIVE toggle, voice is blocked
    cp.set_presence_mode(PresenceMode.SILENT, actor=SpeakerRole.OWNER)
    assert cp.can_speak_proactively() is False


def test_draft_stop_words_and_no_record_intercept():
    cp = ControlPlane()
    assert cp.process_input("стоп", SpeakerRole.OWNER).action == InterceptAction.STOP_SPEAKING
    assert cp.process_input("мимо", SpeakerRole.OWNER).action == InterceptAction.REPAIR_MISS
    assert cp.process_input("короче", SpeakerRole.OWNER).action == InterceptAction.SHORTEN
    assert cp.process_input("не пиши это", SpeakerRole.OWNER).action == InterceptAction.NO_RECORD
    forget = cp.process_input("Кику, забудь про рекламу", SpeakerRole.OWNER)
    assert forget.action == InterceptAction.QUARANTINE_FACT
    assert "реклам" in (forget.target_query or "").lower()


def test_off_mode_silences_stop_words_and_blocks_forget():
    cp = ControlPlane()
    cp.set_presence_mode(PresenceMode.OFF, actor=SpeakerRole.OWNER)

    for cmd in ("мимо", "короче", "Кику, забудь про визор", "привет"):
        res = cp.process_input(cmd, SpeakerRole.OWNER)
        assert res.action == InterceptAction.STOP_SPEAKING
        assert res.message == ""
        assert res.record_allowed is False

    # Only owner wake command restores mode from OFF
    wake = cp.process_input("Кику, дежурный режим", SpeakerRole.OWNER)
    assert wake.action == InterceptAction.SWITCH_MODE
    assert cp.presence_mode == PresenceMode.DUTY


def test_guest_mode_blocks_owner_forget_and_non_owner_failure_logging():
    cp = ControlPlane()
    cp.set_audience(Audience.GUEST, actor=SpeakerRole.OWNER)
    assert cp.can_log_failure(SpeakerRole.OWNER) is False
    assert cp.can_log_failure(SpeakerRole.GUEST) is False

    # Even owner cannot write quarantine while GUEST lock is active
    denied = cp.process_input("Кику, забудь про визор", SpeakerRole.OWNER)
    assert denied.action == InterceptAction.DENIED

    # In INNER_CIRCLE, non-owner cannot log failure_events
    cp.set_audience(Audience.INNER_CIRCLE, actor=SpeakerRole.OWNER)
    assert cp.can_log_failure(SpeakerRole.INNER_CIRCLE) is False
    assert cp.can_log_failure(SpeakerRole.OWNER) is True
