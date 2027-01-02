# Sensor Calibration: T24, T30, T50 and Ps30

Applies to: suspected sensor drift or a sensor reading that disagrees with the model
and with physically related parameters.

## Symptoms

- A single sensor (T24, T30, T50 or Ps30) shows a step change with no matching change
  in related parameters.
- Reading frozen at a constant value, or noisy with spikes.
- Health model flags an anomaly that disappears when the sensor is excluded.

## Likely causes

- Thermocouple junction degradation or loose harness connector.
- Pressure transducer drift or a blocked sense line (Ps30).
- Moisture in connectors; chafed wiring.

## Required parts

- SNS-T24 (LPC outlet temperature probe)
- SNS-T30 (HPC outlet temperature probe)
- SNS-EGT (LPT outlet thermocouple harness)
- SNS-PRS (HPC outlet static pressure transducer)
- SEAL-LAB (probe boss gaskets)

## Skills

- Avionics/electrical technician, B2 licence or equivalent
- Calibration technician with traceable reference equipment

## Procedure

1. Apply lock-out/tag-out per lockout_tagout.md; de-energise the engine control unit.
2. Compare the suspect sensor with redundant channels and physically related sensors.
3. Inspect connectors and harness for corrosion, moisture and chafing.
4. Measure thermocouple loop resistance and insulation resistance.
5. Check temperature probes with a dry-block calibrator at three points.
6. Check Ps30 with a pressure calibrator; blow out the sense line with dry air.
7. Replace out-of-tolerance probes (SNS-T24, SNS-T30, SNS-EGT, SNS-PRS).
8. Record as-found and as-left values in the work order; flag the data for model retraining.

## Safety

- Engine control unit de-energised before disconnecting sensors.
- Probes may be hot after engine run; allow cool-down.
- Calibration equipment must be in date.
