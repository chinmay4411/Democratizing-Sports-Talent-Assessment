/**
 * High-fidelity demo datasets for Sports Biomechanics AI.
 * Used for instant live preview and offline demonstration.
 */

export const DEMO_DATASETS = {
  long_jump: {
    status: 'success',
    sport: 'long_jump',
    athlete_name: 'Alex Powell',
    score_details: {
      normalized_score: 88.5,
      raw_value: 7.42,
      benchmark: 8.5,
      category: 'Advanced',
      grade: 'A',
      interpretation: 'Excellent collegiate technique with strong horizontal velocity and optimal takeoff flight trajectory.',
      level_comparison: {
        Youth: { benchmark: 3.5, percentage: 100, achieved: true },
        'High School': { benchmark: 5.5, percentage: 100, achieved: true },
        College: { benchmark: 7.0, percentage: 100, achieved: true },
        National: { benchmark: 7.8, percentage: 95.1, achieved: false },
        Elite: { benchmark: 8.5, percentage: 87.3, achieved: false }
      }
    },
    metrics: {
      takeoff_angle: { value: 20.8, unit: '°', optimal: '18° - 22°', status: 'optimal', label: 'Takeoff Angle' },
      horizontal_velocity: { value: 10.15, unit: 'm/s', optimal: '9.0 - 11.0 m/s', status: 'optimal', label: 'Approach Velocity' },
      com_max_height: { value: 0.82, unit: 'norm', optimal: '0.70 - 0.90', status: 'optimal', label: 'COM Apex Height' },
      flight_time: { value: 0.89, unit: 's', optimal: '0.80 - 1.00 s', status: 'optimal', label: 'Air Time' },
      knee_power_index: { value: 0.86, unit: 'idx', optimal: '0.70 - 1.00', status: 'optimal', label: 'Knee Extension Power' },
      landing_stability: { value: 0.14, unit: 'var', optimal: '< 0.25', status: 'optimal', label: 'Landing Symmetry' }
    },
    radar_metrics: [
      { axis: 'Takeoff Angle', value: 92, optimal: 100 },
      { axis: 'Horizontal Speed', value: 95, optimal: 100 },
      { axis: 'COM Peak', value: 88, optimal: 100 },
      { axis: 'Air Time', value: 89, optimal: 100 },
      { axis: 'Knee Drive', value: 85, optimal: 100 },
      { axis: 'Symmetry', value: 91, optimal: 100 }
    ],
    trajectory: [
      { x: 0.1, y: 0.8 }, { x: 0.2, y: 0.76 }, { x: 0.3, y: 0.65 },
      { x: 0.42, y: 0.48 }, { x: 0.55, y: 0.35 }, { x: 0.68, y: 0.42 },
      { x: 0.78, y: 0.58 }, { x: 0.88, y: 0.78 }
    ],
    analysis: {
      predicted_distance: 7.42,
      score: 88.5,
      grade: 'A',
      strengths: [
        'Near-perfect takeoff angle of 20.8° (optimal collegiate range 18°-22°), minimizing deceleration upon board contact.',
        'High horizontal approach speed (10.15 m/s) with exceptional torso posture stability into the penultimate stride.',
        'Symmetrical bilateral ground reaction force distribution resulting in balanced landing alignment.'
      ],
      improvements: [
        'Knee extension on the lead leg reaches full lockout 0.04s later than elite benchmark.',
        'Slight torso tilt backward on initial flight phase causes early flight stall.'
      ],
      recommendations: [
        'Incorporate single-leg box drop jumps (4 sets x 5 reps) to shorten ground contact duration at the board.',
        'Practice penultimate stride rhythm drills using 6-stride approach checkmarks to reinforce forward hip momentum.',
        'Perform hurdle plyometrics emphasizing tall chest posture through takeoff extension.'
      ]
    }
  },

  high_jump: {
    status: 'success',
    sport: 'high_jump',
    athlete_name: 'Elena Rostova',
    score_details: {
      normalized_score: 92.4,
      raw_value: 2.18,
      benchmark: 2.4,
      category: 'Elite',
      grade: 'A+',
      interpretation: 'World-class curve approach efficiency with outstanding bar clearance arch flexibility.',
      level_comparison: {
        Youth: { benchmark: 1.2, percentage: 100, achieved: true },
        'High School': { benchmark: 1.7, percentage: 100, achieved: true },
        College: { benchmark: 2.0, percentage: 100, achieved: true },
        National: { benchmark: 2.2, percentage: 99.1, achieved: false },
        Elite: { benchmark: 2.4, percentage: 90.8, achieved: false }
      }
    },
    metrics: {
      takeoff_angle: { value: 68.5, unit: '°', optimal: '60° - 75°', status: 'optimal', label: 'Takeoff Angle' },
      vertical_velocity: { value: 4.12, unit: 'm/s', optimal: '3.0 - 4.5 m/s', status: 'optimal', label: 'Vertical Lift' },
      com_peak_height: { value: 0.91, unit: 'norm', optimal: '0.75 - 0.95', status: 'optimal', label: 'Peak Clearance' },
      arch_angle: { value: 141.0, unit: '°', optimal: '135° - 150°', status: 'optimal', label: 'Thoracic Arch' },
      arm_swing_speed: { value: 3.25, unit: 'norm', optimal: '2.0 - 3.5', status: 'optimal', label: 'Double Arm Drive' },
      curve_efficiency: { value: 0.81, unit: 'ratio', optimal: '0.65 - 0.85', status: 'optimal', label: 'Inward Lean' }
    },
    radar_metrics: [
      { axis: 'Takeoff Angle', value: 95, optimal: 100 },
      { axis: 'Vertical Lift', value: 92, optimal: 100 },
      { axis: 'Peak Apex', value: 96, optimal: 100 },
      { axis: 'Back Arch', value: 94, optimal: 100 },
      { axis: 'Arm Swing', value: 90, optimal: 100 },
      { axis: 'Curve Lean', value: 89, optimal: 100 }
    ],
    trajectory: [
      { x: 0.15, y: 0.85 }, { x: 0.28, y: 0.72 }, { x: 0.42, y: 0.45 },
      { x: 0.52, y: 0.24 }, { x: 0.62, y: 0.22 }, { x: 0.72, y: 0.38 },
      { x: 0.82, y: 0.68 }, { x: 0.90, y: 0.88 }
    ],
    analysis: {
      predicted_distance: 2.18,
      score: 92.4,
      grade: 'A+',
      strengths: [
        'Flawless Fosbury Flop arch angle of 141° creates optimal center-of-mass bar contouring.',
        'High vertical velocity generation (4.12 m/s) through dynamic conversion of curved approach momentum.',
        'Coordinated double-arm swing adds an estimated 6.2cm to peak vertical center of mass displacement.'
      ],
      improvements: [
        'Heels drop slightly prematurely after pelvis passes crossbar plane.',
        'Final approach stride length could be extended by 4cm to optimize plant angle.'
      ],
      recommendations: [
        'Perform bar clearance drill progressions with elevated foam mats to practice delayed heel whip.',
        'Implement J-curve run-ups with radar velocity timing gates to stabilize takeoff rhythm.',
        'Execute back bridges and thoracic spine foam roll mobility routines 3x weekly.'
      ]
    }
  }
};
