# HPC Degradation: Compressor Wash and Blade Inspection

Applies to: high-pressure compressor (HPC) degradation flagged by the RUL model or by
trend monitoring of HPC outlet temperature (T30) and static pressure (Ps30).

## Symptoms

- High compressor outlet temperature: T30 trending up at constant power setting.
- High LPT outlet temperature (T50) and rising EGT margin consumption.
- HPC outlet static pressure (Ps30) trending up; corrected core speed (Nc) drifting.
- Fuel flow to Ps30 ratio (phi) decreasing, indicating lower compressor efficiency.
- Predicted remaining useful life (RUL) falling faster than fleet average.

## Likely causes

- Airfoil fouling from dust, salt or hydrocarbon deposits (recoverable by wash).
- Blade tip erosion and increased tip clearance (not recoverable by wash).
- Leading-edge damage from foreign object debris (FOD).
- Variable stator vane (VSV) rigging out of tolerance.

## Required parts

- HPC-WASH (wash solution, nozzle manifold, drain bags)
- HPC-BLADE (stage blade set, only if blades exceed erosion limits)
- SEAL-LAB (case and borescope port seals)
- SEAL-BSC

## Skills

- Engine mechanic, B1 licence or equivalent
- Level 2 borescope inspector for blade assessment
- NDT technician if blade replacement is required

## Procedure

1. Apply lock-out/tag-out per lockout_tagout.md before any work on the engine.
2. Review the last 50 cycles of T30, T50, Ps30 and phi trends; record the baseline.
3. Perform an on-wing water/solvent compressor wash with HPC-WASH at motoring speed.
4. Dry-motor the engine for 2 minutes and run at idle for 5 minutes to dry the gas path.
5. Re-run a power assurance check; compare T30 and T50 with the pre-wash baseline.
6. If T30 margin does not recover, borescope the HPC stages per borescope_inspection.md.
7. Measure tip erosion and leading-edge damage against the engine manual limits.
8. Replace the blade set (HPC-BLADE) and seals (SEAL-LAB) if limits are exceeded.
9. Close the work order with before/after trend values attached.

## Safety

- Engine must be locked out and tagged out; ignition circuit breakers pulled and tagged.
- Wash solution is an eye and skin irritant: wear goggles, nitrile gloves and apron.
- Collect and dispose of wash effluent as hazardous waste.
- Do not motor the engine with personnel within the inlet or exhaust danger areas.
