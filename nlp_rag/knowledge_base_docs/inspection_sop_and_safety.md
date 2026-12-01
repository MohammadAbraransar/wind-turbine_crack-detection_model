# Wind Turbine Blade Inspection SOP & System Limitations

## 1. Rover Optical Acquisition Procedure
- Ensure the Raspberry Pi Arducam feed (`/cam_feed`) is streaming smoothly and continuous autofocus (`AfModeEnum.Continuous`) has locked onto the blade surface before recording defect observations.
- Keep Rover drive controls (`/rover/start`, `/rover/stop`) and PCA9685 gimbal controls (`/gimbal/move`) operated exclusively by authorized personnel; AI inference and NLP services are strictly decoupled from motor actuation.

## 2. Preliminary Severity Classification Rules
Automated preliminary severity (`Low`, `Medium`, `High`, `Critical`) is computed from:
1. Defect category structural criticality weight (`crack` and `delamination` weighted highest; `surface_scratches` lowest).
2. Normalized visible area ratio in the camera frame.
3. Multi-frame tracking persistence (`observation_count >= 5` adds persistence weight).

## 3. Mandatory Limitations & Certified NDE Requirement
- **No Certified Structural Claims:** 2D monocular camera imagery without calibrated laser/stereo/photogrammetry scaling CANNOT certify physical crack length (mm), crack depth, subsurface delamination thickness, structural safety margin, or remaining useful life (RUL).
- **Expert Review Gate:** All `Medium`, `High`, and `Critical` suspected defects are flagged `requires_expert_review = true` and must be reviewed by a qualified wind turbine blade engineer before maintenance sign-off.
- **Complementary NDE:** Subsurface verification requires ultrasonic testing (UT), phased-array UT, shearography, or active/passive thermography.
