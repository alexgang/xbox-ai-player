"""Standard Xbox gamepad data structures and Gemini action plan schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ButtonName = Literal[
    "A",
    "B",
    "X",
    "Y",
    "LB",
    "RB",
    "VIEW",
    "MENU",
    "LS",
    "RS",
    "DPAD_UP",
    "DPAD_DOWN",
    "DPAD_LEFT",
    "DPAD_RIGHT",
    "GUIDE",
]

# W3C Standard Gamepad button index mapping (Xbox layout)
# https://w3c.github.io/gamepad/#remapping
BUTTON_TO_W3C_INDEX: dict[str, int] = {
    "A": 0,
    "B": 1,
    "X": 2,
    "Y": 3,
    "LB": 4,
    "RB": 5,
    # 6 = LT (analog), 7 = RT (analog)
    "VIEW": 8,
    "BACK": 8,
    "MENU": 9,
    "START": 9,
    "LS": 10,
    "L3": 10,
    "RS": 11,
    "R3": 11,
    "DPAD_UP": 12,
    "DPAD_DOWN": 13,
    "DPAD_LEFT": 14,
    "DPAD_RIGHT": 15,
    "GUIDE": 16,
    "XBOX": 16,
}

# Helpful aliases that VLMs occasionally emit
BUTTON_ALIASES: dict[str, str] = {
    "BACK": "VIEW",
    "SELECT": "VIEW",
    "START": "MENU",
    "L3": "LS",
    "R3": "RS",
    "UP": "DPAD_UP",
    "DOWN": "DPAD_DOWN",
    "LEFT": "DPAD_LEFT",
    "RIGHT": "DPAD_RIGHT",
    "XBOX": "GUIDE",
    "HOME": "GUIDE",
}

ALLOWED_CANONICAL_BUTTONS: frozenset[str] = frozenset(
    {
        "A",
        "B",
        "X",
        "Y",
        "LB",
        "RB",
        "VIEW",
        "MENU",
        "LS",
        "RS",
        "DPAD_UP",
        "DPAD_DOWN",
        "DPAD_LEFT",
        "DPAD_RIGHT",
        "GUIDE",
    }
)


def clamp(value: float, low: float, high: float) -> float:
    """Clamp numeric value into [low, high]."""
    return max(low, min(high, float(value)))


def normalize_button_name(name: str) -> str | None:
    """Normalize button aliases to canonical Xbox button names."""
    cleaned = name.strip().upper().replace("-", "_").replace(" ", "_")
    cleaned = BUTTON_ALIASES.get(cleaned, cleaned)
    if cleaned in ALLOWED_CANONICAL_BUTTONS:
        return cleaned
    return None


class GamepadState(BaseModel):
    """Intuitive Xbox controller state.

    Coordinate convention (AI-friendly):
    - lx, rx: -1.0 = full left, +1.0 = full right
    - ly, ry: +1.0 = full UP / forward, -1.0 = full DOWN / backward
      (Automatically inverted to W3C Gamepad API where Y-up is -1.0.)
    - lt, rt: 0.0 = released, 1.0 = fully pressed
    """

    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0
    buttons: list[str] = Field(default_factory=list)

    @field_validator("lx", "ly", "rx", "ry", mode="before")
    @classmethod
    def _clamp_stick(cls, value: float) -> float:
        return clamp(value, -1.0, 1.0)

    @field_validator("lt", "rt", mode="before")
    @classmethod
    def _clamp_trigger(cls, value: float) -> float:
        return clamp(value, 0.0, 1.0)

    @field_validator("buttons", mode="before")
    @classmethod
    def _normalize_buttons(cls, value: list[str] | set[str] | None) -> list[str]:
        if not value:
            return []
        result: list[str] = []
        seen: set[str] = set()
        for raw in value:
            norm = normalize_button_name(str(raw))
            if norm and norm not in seen:
                seen.add(norm)
                result.append(norm)
        return result

    def is_neutral(self, epsilon: float = 1e-3) -> bool:
        """Return True if all axes, triggers, and buttons are released."""
        return (
            abs(self.lx) < epsilon
            and abs(self.ly) < epsilon
            and abs(self.rx) < epsilon
            and abs(self.ry) < epsilon
            and self.lt < epsilon
            and self.rt < epsilon
            and len(self.buttons) == 0
        )

    def to_w3c_payload(self) -> dict[str, object]:
        """Convert to W3C Standard Gamepad payload for browser injection.

        Note: W3C axes[1] and axes[3] use -1.0 for UP and +1.0 for DOWN.
        """
        buttons = [{"pressed": False, "touched": False, "value": 0.0} for _ in range(17)]

        for btn in self.buttons:
            idx = BUTTON_TO_W3C_INDEX.get(btn)
            if idx is not None and 0 <= idx < 17:
                buttons[idx] = {"pressed": True, "touched": True, "value": 1.0}

        # Analog triggers occupy indices 6 (LT) and 7 (RT)
        lt_val = clamp(self.lt, 0.0, 1.0)
        rt_val = clamp(self.rt, 0.0, 1.0)
        buttons[6] = {
            "pressed": lt_val > 0.1,
            "touched": lt_val > 0.01,
            "value": round(lt_val, 4),
        }
        buttons[7] = {
            "pressed": rt_val > 0.1,
            "touched": rt_val > 0.01,
            "value": round(rt_val, 4),
        }

        return {
            "axes": [
                round(clamp(self.lx, -1.0, 1.0), 4),
                round(clamp(-self.ly, -1.0, 1.0), 4),
                round(clamp(self.rx, -1.0, 1.0), 4),
                round(clamp(-self.ry, -1.0, 1.0), 4),
            ],
            "buttons": buttons,
        }


class ActionStep(BaseModel):
    """One timed control slice inside a real-time action chunk."""

    lx: float = Field(default=0.0, description="Left stick X (-1.0 left to +1.0 right)")
    ly: float = Field(default=0.0, description="Left stick Y (+1.0 up/forward to -1.0 down/back)")
    rx: float = Field(default=0.0, description="Right stick camera X (-1.0 left to +1.0 right)")
    ry: float = Field(default=0.0, description="Right stick camera Y (+1.0 up to -1.0 down)")
    lt: float = Field(default=0.0, description="Left trigger (0.0 to 1.0)")
    rt: float = Field(default=0.0, description="Right trigger (0.0 to 1.0)")
    buttons: list[str] = Field(
        default_factory=list,
        description="Buttons held during this step: A, B, X, Y, LB, RB, VIEW, MENU, LS, RS, DPAD_UP/DOWN/LEFT/RIGHT",
    )
    duration_ms: int = Field(
        default=180,
        description="Duration in milliseconds (clamped to 40..1500ms).",
    )
    note: str = Field(default="", description="Short label for HUD and logs.")

    @field_validator("lx", "ly", "rx", "ry", mode="before")
    @classmethod
    def _clamp_stick(cls, value: float) -> float:
        return clamp(value, -1.0, 1.0)

    @field_validator("lt", "rt", mode="before")
    @classmethod
    def _clamp_trigger(cls, value: float) -> float:
        return clamp(value, 0.0, 1.0)

    @field_validator("duration_ms", mode="before")
    @classmethod
    def _clamp_duration(cls, value: int) -> int:
        return max(40, min(1500, int(value)))

    @field_validator("buttons", mode="before")
    @classmethod
    def _normalize_buttons(cls, value: list[str] | None) -> list[str]:
        if not value:
            return []
        result: list[str] = []
        seen: set[str] = set()
        for raw in value:
            norm = normalize_button_name(str(raw))
            if norm and norm not in seen:
                seen.add(norm)
                result.append(norm)
        return result

    def to_gamepad_state(self) -> GamepadState:
        """Project this ActionStep into a GamepadState."""
        return GamepadState(
            lx=self.lx,
            ly=self.ly,
            rx=self.rx,
            ry=self.ry,
            lt=self.lt,
            rt=self.rt,
            buttons=list(self.buttons),
        )


class ActionPlan(BaseModel):
    """Structured real-time decision returned by Gemini."""

    situation: str = Field(
        default="",
        description="Very brief 1-sentence observation of AI character, enemies, obstacles, and human teammate.",
    )
    tactic: str = Field(
        default="",
        description="Short tactical intent (e.g., 'dodge incoming attack', 'help teammate pull lever').",
    )
    urgent: bool = Field(
        default=False,
        description="True if this plan should immediately interrupt/preempt any running action chunk (e.g., dodge/parry/save).",
    )
    actions: list[ActionStep] = Field(
        default_factory=list,
        description="1 to 5 micro-action slices covering the next ~400 to 1200ms.",
    )
    observed_at: float | None = Field(
        default=None,
        description="Optional observation timestamp (monotonic seconds) the plan was derived from; used to expire stale decisions.",
    )

    @field_validator("actions", mode="after")
    @classmethod
    def _cap_actions(cls, value: list[ActionStep]) -> list[ActionStep]:
        return value[:6]
