# The thermal model: what it is, and what it is not

## What it represents
The model (called m2a in the earlier protocol) describes how the bath temperature T follows the
temperature setpoint SP that the machine controller is tracking, one minute at a time:

    T[k+1] = T[k] + clip( (SP[k-d] - T[k]) * a , -rc , +rh ),    a = 1 - exp(-1/tau)

It is a closed-loop input-output model: the input is the controller's own setpoint, the output is the
measured bath temperature. Everything between them (the controller, steam valve, heat exchanger, pump
circulation, liquor and fabric heat capacity, heat losses, sensor) is lumped into four numbers.

## Inputs
- Recorded setpoint (controller channel 25), in C.
- The measured temperature at the start of a run (the model is initialised from it).
Not used: steam or cooling-water flow, liquor mass, level, inflow, dyes and chemicals, ambient
temperature. Most of these are not logged per minute.

## Parameters (one set per machine type)
| Parameter | Meaning in the equation | How it was obtained |
| --- | --- | --- |
| tau (min) | time constant of the closed-loop response | grid search (1 to 30 min) minimising free-run temperature error on the identification months |
| d (min) | dead time between setpoint and response | same grid search (0 to 10 min) |
| rh, rc (C/min) | largest heating and cooling step per minute | NOT fitted: the 99th percentile of observed one-minute temperature rises and falls in the identification data |

Fitted on the identification months (August 2025 to January 2026), selected on February to March 2026,
evaluated on April to September 2026 under the earlier locked protocol.

## Physical interpretation
These are effective closed-loop estimates, not physical constants.
- tau comes out at 1 to 2 minutes and d at 0 for every machine type. This does not mean the bath can heat
  in two minutes. It means the controller ramps its setpoint at a rate the machine can follow, so the
  measured temperature stays within a minute or two of the setpoint. The physics is hidden inside the
  setpoint program and the controller.
- rh and rc (about 7 to 19 C/min) are far above realistic heating rates. They are high quantiles of
  one-minute changes in a channel logged at about 1 C resolution, so they rarely constrain the model.
- Nothing in the model is a heat capacity, a heat-transfer coefficient or a steam power.

## Consequence for forecasting
Because the temperature follows the setpoint closely, the key to forecasting the temperature is
knowing where the setpoint will go. Holding the setpoint at its current value makes the model collapse
onto the "held setpoint" baseline after a few minutes. A program-informed setpoint path, or a learned
correction, is needed to do better (see docs/FORECAST_PROTOCOL.md and docs/PLANNED_PATH.md).

## Would a physics-informed neural network (PINN) help? Not yet.
A physically grounded model would start from a lumped energy balance of the bath:

    (m_l c_l + m_f c_f + C_m) dT/dt = Q_heat(t) - Q_cool(t) - UA (T - T_amb) - m_in c_l (T - T_in)

| Quantity | Status in this data |
| --- | --- |
| T | logged, about 1 C resolution, on change |
| m_l (liquor mass) | only indirectly: back-calculated liquor volume from recipe g/l lines; a level channel exists, unit unconfirmed |
| m_f (fabric mass) | back-calculated from recipe % lines |
| C_m (machine heat capacity), UA (losses) | unknown |
| Q_heat (steam), Q_cool (cooling water) | not logged per minute (no valve position or flow) |
| m_in, T_in (water inflow and temperature) | inflow channel in part of the batches, unit unconfirmed; inlet temperature not logged |
| T_amb | not logged |

Identifiability: the heating and cooling powers are the controller's actions and are not measured. With
them unknown, the data can only fix ratios such as Q_heat / (total heat capacity); heat capacity, losses
and power cannot be separated, and the closed loop hides the plant behind the controller. A PINN fitted
now would mostly learn the same setpoint-following behaviour under a physics label.
Prerequisites before it is worth trying: per-minute steam valve position or steam flow, cooling-water
flow, confirmed level and inflow units, and inlet water temperature. Until then it stays future work.
