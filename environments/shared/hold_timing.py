"""Physical targets for anatomical Hold. The endurance trial is diagnostic only."""

HOLD_CONTROL_HZ = 100
HOLD_SECONDS = 10
ENDURANCE_SECONDS = 20
ENDURANCE_SETTLE_SECONDS = 4

# Both open-water physics clocks divide one policy decision exactly.
SWIM_OPERATING_S = 0.002
SWIM_REFERENCE_S = 0.001
SWIM_TIMESTEPS_S = (SWIM_OPERATING_S, SWIM_REFERENCE_S)
SWIM_TIMESTEPS_MS = tuple(round(dt * 1000) for dt in SWIM_TIMESTEPS_S)
