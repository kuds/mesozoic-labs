/**
 * Typed website adapter for the generated public species catalog.
 *
 * Each catalog row is a model: a species in one embodiment, named by its species ID and its embodiment
 * (`anatomical` or `robot`) and never by an alias (decision D-D33).
 */

import generatedCatalog from './species.generated.json';

export type TrainingBackend = 'stable-baselines3' | 'jax-mjx';

/** Units a deliverable headline metric can carry (species_catalog.HEADLINE_UNITS). */
export type HeadlineUnit = 'percent' | 'm/s' | 'ratio';

export interface SpeciesVideo {
  path: string;
  algorithm: string;
  backend: TrainingBackend;
  backendVersion: string | null;
  modelRevisionStatus: 'current' | 'historical';
  verificationStatus: 'verified' | 'unverified';
  repositoryCommit: string | null;
  modelHash: string | null;
  configHash: string | null;
}

export interface AdvancementGate {
  /** Declared curriculum gate kind; none/v1 marks a non-advancing pilot. */
  gateKind: string | null;
  /** Measured gate kind a none/v1 pilot is waiting on (recover_quality/v1). */
  pendingGateKind: string | null;
  minAverageReward: number | null;
  minAverageEpisodeLength: number | null;
  minAverageForwardVelocity: number | null;
  /** hold_quality/v1 criteria; null on every other gate kind. */
  minFullHorizonFraction: number | null;
  maxUnsupportedDuty: number | null;
  maxUnsupportedDutyUcb: number | null;
  /** recover_quality/v1 criteria; null on every other gate kind. */
  minRecoverySuccessLcb: number | null;
  minPairedSuccessDeltaLcb: number | null;
  recoveryTRecoverSteps: number | null;
  recoveryDwellSteps: number | null;
  /** hold_quality/v2 bar (the binomial LCB95 on clean episodes; the six-heading certificate's per-heading and
   * grouped bar too) and settle window; null on every other gate kind. */
  minCleanStanceLcb: number | null;
  settleSteps: number | null;
  /** hold_quality/v2 statue-relative reward rail (a fraction of the statue panel's mean); null when undeclared. */
  minAverageRewardStatueRatio: number | null;
  /** hold_quality/v2 panel rail: the most episodes that may end early or fail a hop-or-fall criterion; null when undeclared. */
  maxHopOrFallEpisodes: number | null;
  /** hold_quality/v2 per-episode criteria the stage declares (the six-heading certificate's too), in report
   * order; empty on every other gate kind. */
  stanceEpisodeCriteria: StanceEpisodeCriterion[];
  /** command_tracking/v1 bars (decision D-D61): the profile's families, the gait clause and the gate's tolerance
   * overrides as the stage declares them; null on every other gate kind. */
  commandTracking: CommandTrackingGate | null;
  minEvaluationEpisodes: number;
  requiredConsecutive: number;
}

/**
 * The command_tracking/v1 gait clause's bars, in the order the gate scores them and the catalog renders them
 * (command_tracking_gate.GAIT_CRITERIA, which test_website_command_criteria_follow_the_gate pins this list to).
 */
export const COMMAND_GAIT_CRITERIA = [
  'min_alternation_index',
  'min_pair_alternation_index',
  'max_simultaneous_fraction',
  'max_hop_flight_fraction',
  'min_lead_swaps_per_stride',
  'max_foot_contact_fraction',
  'max_phantom_support_fraction',
  'max_flight_fraction',
  'min_limb_duty',
] as const;

/** The command_tracking/v1 per-gate tolerance overrides, in command_tracking_gate.TOLERANCE_OVERRIDE_KEYS order. */
export const COMMAND_TOLERANCE_OVERRIDES = [
  'gate_velocity_tolerance',
  'gate_yaw_rate_tolerance',
  'gate_heading_tolerance',
  'gate_stop_speed_tolerance',
  'gate_stop_yaw_rate_tolerance',
] as const;

export type CommandGaitCriterionKey = (typeof COMMAND_GAIT_CRITERIA)[number];
export type CommandToleranceOverrideKey = (typeof COMMAND_TOLERANCE_OVERRIDES)[number];

/** One declared gait-clause bar: its TOML key (min_* a floor, max_* a ceiling) and its value. */
export interface CommandGaitCriterion {
  key: CommandGaitCriterionKey;
  bar: number;
}

/** One declared gate tolerance override: its TOML key and its value. */
export interface CommandToleranceOverride {
  key: CommandToleranceOverrideKey;
  value: number;
}

/**
 * A command_tracking/v1 stage's declared bars. The walk profile (every committed locomote stage since decision D-D62)
 * fills the cruise and stand fields, the follow profile the follow fields; the other profile's read null.
 */
export interface CommandTrackingGate {
  profile: string;
  minCruiseEpisodes: number | null;
  minStandEpisodes: number | null;
  minCruiseSurvivalLcb: number | null;
  minCruiseSuccessLcb: number | null;
  minCruiseTrackingFraction: number | null;
  minCruiseSpeedRatio: number | null;
  minStandHoldFraction: number | null;
  minStandSuccessFraction: number | null;
  maxStandFalls: number | null;
  maxStandDisplacementM: number | null;
  minStandAllLimbSupportFraction: number | null;
  maxStandTouchdownRate: number | null;
  minFollowEpisodes: number | null;
  minFollowCommandEpisodes: number | null;
  minFollowHorizonS: number | null;
  minFollowSurvivalLcb: number | null;
  minFollowSuccessLcb: number | null;
  minFollowTrackingFraction: number | null;
  minFollowEventSettleFraction: number | null;
  minFollowStopSettleFraction: number | null;
  minFollowTurnSettleFraction: number | null;
  minFollowCourseFraction: number | null;
  followCourseDistanceM: number | null;
  minFollowReferenceDeltaLcb: number | null;
  /** 2 (a biped's clause) or 4 (a quadruped's). */
  gaitLimbs: number | null;
  gaitCriteria: CommandGaitCriterion[];
  toleranceOverrides: CommandToleranceOverride[];
}

/**
 * The hold_quality/v2 per-episode criteria, in the order the gate scores and
 * reports them (stance_gate_v2.EPISODE_CRITERION_KEYS, which
 * test_website_stance_criteria_follow_the_gate pins this list to).
 */
export const STANCE_V2_EPISODE_CRITERIA = [
  'min_all_feet_support',
  'max_touchdown_rate',
  'max_window_displacement_m',
  'min_foot_load_share',
  'max_actuator_saturation_fraction',
  'max_settle_airborne_substeps',
  'max_settle_peak_floor_force_bw',
  'min_foot_load_share_windowed',
  'max_foot_contact_fraction',
  'max_phantom_support_fraction',
  'max_nonfoot_load_fraction',
  'max_settle_stance_width_change_m',
  'min_support_geom_duty',
  'min_support_geom_coverage',
  'max_sole_tilt_deg',
  'max_sole_tilt_excess_deg',
  'max_sole_corner_lift_m',
  'min_sole_contacts',
  'max_episode_yaw_change_deg',
  'max_settle_touchdowns',
  'max_sole_cop_fore_aft',
  'max_window_airborne_substeps',
  'max_window_peak_floor_force_bw',
  'max_foot_cop_fore_aft',
  'min_foot_load_share_statue_ratio',
] as const;

export type StanceEpisodeCriterionKey = (typeof STANCE_V2_EPISODE_CRITERIA)[number];

/** One declared hold_quality/v2 criterion: its TOML key (min_* a floor, max_* a ceiling) and its bar. */
export interface StanceEpisodeCriterion {
  key: StanceEpisodeCriterionKey;
  bar: number;
}

export interface PlantLayerContract {
  schema: string;
  revision: number;
  sha256: string;
}

export interface PlantContract {
  bundleSha256: string;
  sourceClosureSha256: string;
  policyInterface: PlantLayerContract & {observationSchema: string};
  physics: PlantLayerContract;
  visual: PlantLayerContract;
}

export interface SpeciesStage {
  /** Semantic stage id from the stage manifest (hold/recover/...). */
  id: string;
  /** 1-based curriculum position; display only, never identity. */
  position: number;
  /** Historical stage number, or null for semantic-only stages (recover). */
  number: number | null;
  /** Canonical display reference: the legacy number, or the id. */
  label: string;
  name: string;
  title: string;
  description: string;
  configPath: string;
  timesteps: number;
  /** True when the stage's checkpoint is a published behavior deliverable. */
  deliverable: boolean;
  /** Stage id this node warm-starts from, or null for a root node. */
  warmStartFrom: string | null;
  /** Behavior recipe label (hold/recover/locomote) the node belongs to, or null. */
  recipe: string | null;
  /** Distinct-seed runs a deliverable needs before it stops being provisional (plan §4.5, D-B9; default 1). */
  certificationSeeds: number;
  advancementGate: AdvancementGate;
  video: SpeciesVideo | null;
}

export interface ResultProvenance {
  modelRevisionStatus: 'current' | 'historical';
  verificationStatus: 'verified' | 'unverified';
  evaluationEpisodes: number | null;
  repositoryCommit: string | null;
  modelHash: string | null;
  configHash: string | null;
}

export interface ResultStage {
  id: string;
  position: number;
  number: number | null;
  label: string;
  /** Recipe label and deliverable flag from the CURRENT manifest entry. */
  recipe: string | null;
  deliverable: boolean;
  name: string;
  description: string;
  timesteps: number;
  bestEvalReward: number | null;
  selectedModelReward: number | null;
  finalEvalReward: number | null;
  averageForwardVelocity: number | null;
  averageEpisodeLength: number | null;
  successRate: number | null;
  courseEligibleStarts: number | null;
  courseCompletions: number | null;
  trainingTime: string | null;
  passed: boolean | null;
  /** Gate kind the summary recorded the verdict under; null when unrecorded. */
  gateKind: string | null;
  /** Gate kind the species declares for this stage today. */
  currentGateKind: string | null;
  /** True when the verdict was earned under an unrecorded or no-longer-declared gate. */
  gateRetired: boolean;
}

/** One statistic a deliverable's certifying gate measured (decision D-A9). */
export interface HeadlineMetric {
  key: string;
  label: string;
  /** Null when the summary does not record the statistic (hold/recover until a later phase — decision D-B15). */
  value: number | null;
  unit: HeadlineUnit;
}

/** One published behavior checkpoint of a schema-4 result, in manifest order. */
export interface ResultDeliverable {
  stageId: string;
  /** The summary's stage key ("2" for a numbered stage, the id otherwise). */
  stageKey: string;
  label: string;
  recipe: string | null;
  gateKind: string | null;
  certified: boolean;
  modelHash: string;
  /** Runs certifying this node in the published bundle: this run plus its replicates (plan §4.5, D-B16). */
  replicationCount: number;
  /** The CURRENT config's certification_seeds; provisional is replicationCount < certificationSeeds (D-B10/D-B11). */
  certificationSeeds: number;
  provisional: boolean | null;
  replicated: boolean;
  headline: HeadlineMetric[];
}

export interface PublishedResult {
  summaryPath: string;
  algorithm: string;
  backend: TrainingBackend;
  backendVersion: string | null;
  date: string;
  hardware: string | null;
  seed: number | null;
  parallelEnvironments: number | null;
  totalTimesteps: number;
  totalTrainingTime: string | null;
  finalAverageReward: number | null;
  /** Fastest stage velocity the summary reports; headlineFor's headline only for a result without deliverables. */
  maxAverageForwardVelocity: number | null;
  provenance: ResultProvenance;
  /** Never synthesized; the catalog publishes no result without one (decision D-D63 retired schema 2). */
  deliverables: ResultDeliverable[];
  primaryDeliverable: string | null;
  targetDeliverable: string | null;
  stages: ResultStage[];
}

export interface SuccessMetric {
  backends: TrainingBackend[];
  key: string;
  label: string;
  definition: string;
}

export interface DeliverableMetric extends SuccessMetric {
  /** The manifest spelling: a stage id or a recipe label. */
  deliverable: string;
  /** The stage the deliverable resolved to. */
  stageId: string;
}

/** One model of the catalog (a species in one embodiment); the type keeps the name the components use. */
export interface Species {
  /** The species ID (its binomial in snake_case) and the embodiment: together, the model's identity. */
  species: string;
  embodiment: string;
  /** The species display name ("Compsognathus longipes"). */
  speciesName: string;
  /** The model display name ("Compsognathus longipes (Robot)"). */
  name: string;
  tagline: string;
  observationDim: number;
  actionDim: number;
  actuators: number;
  gait: 'Bipedal' | 'Quadrupedal';
  specialty: string;
  environmentEntrypoint: string;
  trainingNotebooks: string[];
  model: {
    path: string;
    nq: number;
    nv: number;
    nu: number;
    dynamicMassKg: number;
    plantContract: PlantContract;
  };
  successMetrics: SuccessMetric[];
  deliverableMetrics: DeliverableMetric[];
  stages: SpeciesStage[];
  historicalResults: PublishedResult[];
  featuredResult: PublishedResult | null;
}

// The Raw* types below declare the generated JSON's shape key for key; the
// Python test test_website_adapter_declares_every_exported_key pins each of
// them two-sided against the rows build_catalog() exports.

interface RawStage {
  id: string;
  position: number;
  number: number | null;
  label: string;
  name: string;
  title: string;
  description: string;
  config_path: string;
  timesteps: number;
  deliverable: boolean;
  warm_start_from: string | null;
  recipe: string | null;
  certification_seeds: number;
  advancement_gate: {
    gate_kind: string | null;
    pending_gate_kind: string | null;
    min_avg_reward: number | null;
    min_avg_episode_length: number | null;
    min_avg_forward_velocity: number | null;
    min_full_horizon_fraction: number | null;
    max_unsupported_duty: number | null;
    max_unsupported_duty_ucb: number | null;
    min_recovery_success_lcb: number | null;
    min_paired_success_delta_lcb: number | null;
    recovery_t_recover_steps: number | null;
    recovery_dwell_steps: number | null;
    min_eval_episodes: number;
    required_consecutive: number;
    // hold_quality/v2 and hold_quality_heading/v1 share these keys.
    // Command tracking also uses the two contact thresholds noted below.
    min_clean_hold_lcb?: number | null;
    settle_steps?: number | null;
    min_avg_reward_statue_ratio?: number | null;
    min_all_feet_support?: number | null;
    max_touchdown_rate?: number | null;
    max_window_displacement_m?: number | null;
    min_foot_load_share?: number | null;
    max_actuator_saturation_fraction?: number | null;
    max_settle_airborne_substeps?: number | null;
    max_settle_peak_floor_force_bw?: number | null;
    min_foot_load_share_windowed?: number | null;
    max_foot_contact_fraction?: number | null;
    max_phantom_support_fraction?: number | null;
    max_nonfoot_load_fraction?: number | null;
    max_settle_stance_width_change_m?: number | null;
    min_support_geom_duty?: number | null;
    min_support_geom_coverage?: number | null;
    max_sole_tilt_deg?: number | null;
    max_sole_tilt_excess_deg?: number | null;
    max_sole_corner_lift_m?: number | null;
    min_sole_contacts?: number | null;
    max_episode_yaw_change_deg?: number | null;
    max_settle_touchdowns?: number | null;
    max_sole_cop_fore_aft?: number | null;
    max_hop_or_fall_episodes?: number | null;
    max_window_airborne_substeps?: number | null;
    max_window_peak_floor_force_bw?: number | null;
    max_foot_cop_fore_aft?: number | null;
    min_foot_load_share_statue_ratio?: number | null;
    // command_tracking/v1 (species_catalog._COMMAND_TRACKING_EXPORTED_KEYS): exported, declared or null, on a
    // stage that declares the kind and on no other, so optional here. Its gait clause shares
    // max_foot_contact_fraction and max_phantom_support_fraction with the hold keys above.
    profile?: string | null;
    min_cruise_episodes?: number | null;
    min_stand_episodes?: number | null;
    min_cruise_survival_lcb?: number | null;
    min_cruise_success_lcb?: number | null;
    min_cruise_tracking_fraction?: number | null;
    min_cruise_speed_ratio?: number | null;
    min_stand_hold_fraction?: number | null;
    min_stand_success_fraction?: number | null;
    max_stand_falls?: number | null;
    max_stand_displacement_m?: number | null;
    min_stand_all_limb_support_fraction?: number | null;
    max_stand_touchdown_rate?: number | null;
    min_follow_episodes?: number | null;
    min_follow_command_episodes?: number | null;
    min_follow_horizon_s?: number | null;
    min_follow_survival_lcb?: number | null;
    min_follow_success_lcb?: number | null;
    min_follow_tracking_fraction?: number | null;
    min_follow_event_settle_fraction?: number | null;
    min_follow_stop_settle_fraction?: number | null;
    min_follow_turn_settle_fraction?: number | null;
    min_follow_course_fraction?: number | null;
    follow_course_distance_m?: number | null;
    min_follow_reference_delta_lcb?: number | null;
    gait_limbs?: number | null;
    min_alternation_index?: number | null;
    min_pair_alternation_index?: number | null;
    max_simultaneous_fraction?: number | null;
    max_hop_flight_fraction?: number | null;
    min_lead_swaps_per_stride?: number | null;
    max_flight_fraction?: number | null;
    min_limb_duty?: number | null;
    gate_velocity_tolerance?: number | null;
    gate_yaw_rate_tolerance?: number | null;
    gate_heading_tolerance?: number | null;
    gate_stop_speed_tolerance?: number | null;
    gate_stop_yaw_rate_tolerance?: number | null;
  };
  video: {
    path: string;
    algorithm: string;
    backend: TrainingBackend;
    backend_version: string | null;
    model_revision_status: 'current' | 'historical';
    verification_status: 'verified' | 'unverified';
    repository_commit: string | null;
    model_hash: string | null;
    config_hash: string | null;
  } | null;
}

interface RawResultStage {
  id: string;
  position: number;
  number: number | null;
  label: string;
  recipe: string | null;
  deliverable: boolean;
  name: string;
  description: string;
  timesteps: number;
  best_eval_reward: number | null;
  selected_model_reward: number | null;
  final_eval_reward: number | null;
  avg_forward_vel: number | null;
  avg_episode_length: number | null;
  mean_success_rate: number | null;
  course_eligible_starts?: number | null;
  course_completions?: number | null;
  training_time: string | null;
  stage_passed: boolean | null;
  gate_kind: string | null;
  current_gate_kind: string | null;
  gate_retired: boolean;
}

interface RawHeadlineMetric {
  key: string;
  label: string;
  value: number | null;
  unit: HeadlineUnit;
}

interface RawResultDeliverable {
  id: string;
  stage_key: string;
  label: string;
  recipe: string | null;
  gate_kind: string | null;
  source: string;
  run_kind: string;
  panel_passed: boolean | null;
  pilot: boolean;
  certification_eligible: boolean;
  recorded_certified: boolean;
  certification_status: string;
  certified: boolean;
  model_hash: string;
  replication_count: number;
  certification_seeds: number;
  provisional: boolean | null;
  replicated: boolean;
  headline: RawHeadlineMetric[];
}

interface RawResult {
  summary_path: string;
  algorithm: string;
  backend: TrainingBackend;
  backend_version: string | null;
  date: string;
  hardware: string | null;
  seed: number | null;
  parallel_envs: number | null;
  total_timesteps: number;
  total_training_time: string | null;
  final_avg_reward: number | null;
  max_average_forward_velocity: number | null;
  provenance: {
    model_revision_status: 'current' | 'historical';
    verification_status: 'verified' | 'unverified';
    evaluation_episodes: number | null;
    repository_commit: string | null;
    model_hash: string | null;
    config_hash: string | null;
  };
  deliverables: RawResultDeliverable[];
  primary_deliverable: string | null;
  target_deliverable: string | null;
  stages: RawResultStage[];
}

interface RawPlantLayerContract {
  schema: string;
  revision: number;
  sha256: string;
}

interface RawSuccessMetric {
  backends: TrainingBackend[];
  key: string;
  label: string;
  definition: string;
}

interface RawDeliverableMetric {
  deliverable: string;
  stage_id: string;
  backends: TrainingBackend[];
  key: string;
  label: string;
  definition: string;
}

interface RawSpecies {
  species: string;
  embodiment: string;
  species_display_name: string;
  display_name: string;
  tagline: string;
  gait: 'Bipedal' | 'Quadrupedal';
  specialty: string;
  environment: {
    entrypoint: string;
    observation_dim: number;
    action_dim: number;
  };
  model: {
    path: string;
    nq: number;
    nv: number;
    nu: number;
    dynamic_mass_kg: number;
    plant_contract: {
      bundle_sha256: string;
      source_closure_sha256: string;
      policy_interface: RawPlantLayerContract & {observation_schema: string};
      physics: RawPlantLayerContract;
      visual: RawPlantLayerContract;
    };
  };
  training_notebooks: string[];
  success_metrics: RawSuccessMetric[];
  deliverable_metrics: RawDeliverableMetric[];
  stages: RawStage[];
  historical_results: RawResult[];
}

interface RawCatalog {
  schema_version: number;
  manifest_path: string;
  plant_manifest: {
    path: string;
    schema: string;
    fingerprint_tool_version: number;
    generated_with: {mujoco: string; float_significant_digits: number};
  };
  project_capabilities: Record<string, {label: string; status: string}>;
  notebooks: Array<{id: string; label: string; description: string; path: string}>;
  models: RawSpecies[];
}

const catalog = generatedCatalog as RawCatalog;

// The adapter maps the catalog key for key, so a regenerated JSON of another
// schema would be read through stale field names; refuse it at module load
// (build time) rather than render undefined fields (decision D-A8).
if (catalog.schema_version !== 5) throw new Error(`Generated catalog schema_version must be 5, got ${catalog.schema_version}`);

function adaptSuccessMetric(metric: RawSuccessMetric): SuccessMetric {
  return {
    backends: metric.backends,
    key: metric.key,
    label: metric.label,
    definition: metric.definition,
  };
}

function adaptDeliverableMetric(metric: RawDeliverableMetric): DeliverableMetric {
  return {
    deliverable: metric.deliverable,
    stageId: metric.stage_id,
    backends: metric.backends,
    key: metric.key,
    label: metric.label,
    definition: metric.definition,
  };
}

/** Read a gate's declared thresholds in scoring order, preserving zero limits. */
function declaredCriteria<K extends StanceEpisodeCriterionKey | CommandGaitCriterionKey>(
  gate: RawStage['advancement_gate'],
  keys: readonly K[],
): {key: K; bar: number}[] {
  const criteria: {key: K; bar: number}[] = [];
  for (const key of keys) {
    const bar = gate[key];
    if (bar !== undefined && bar !== null) criteria.push({key, bar});
  }
  return criteria;
}

function adaptStanceEpisodeCriteria(gate: RawStage['advancement_gate']): StanceEpisodeCriterion[] {
  // The contact thresholds also occur on command stages as part of the gait clause.
  if (gate.gate_kind !== 'hold_quality/v2' && gate.gate_kind !== 'hold_quality_heading/v1') return [];
  return declaredCriteria(gate, STANCE_V2_EPISODE_CRITERIA);
}

/** A command_tracking/v1 stage's declared bars, the gait clause and the overrides in gate order; null on a stage of
 * any other kind. */
function adaptCommandTrackingGate(gate: RawStage['advancement_gate']): CommandTrackingGate | null {
  if (gate.gate_kind !== 'command_tracking/v1') return null;
  if (gate.profile === undefined || gate.profile === null) {
    throw new Error('Generated catalog has a command_tracking/v1 gate without its profile');
  }
  const toleranceOverrides: CommandToleranceOverride[] = [];
  for (const key of COMMAND_TOLERANCE_OVERRIDES) {
    const value = gate[key];
    if (value !== undefined && value !== null) toleranceOverrides.push({key, value});
  }
  return {
    profile: gate.profile,
    minCruiseEpisodes: gate.min_cruise_episodes ?? null,
    minStandEpisodes: gate.min_stand_episodes ?? null,
    minCruiseSurvivalLcb: gate.min_cruise_survival_lcb ?? null,
    minCruiseSuccessLcb: gate.min_cruise_success_lcb ?? null,
    minCruiseTrackingFraction: gate.min_cruise_tracking_fraction ?? null,
    minCruiseSpeedRatio: gate.min_cruise_speed_ratio ?? null,
    minStandHoldFraction: gate.min_stand_hold_fraction ?? null,
    minStandSuccessFraction: gate.min_stand_success_fraction ?? null,
    maxStandFalls: gate.max_stand_falls ?? null,
    maxStandDisplacementM: gate.max_stand_displacement_m ?? null,
    minStandAllLimbSupportFraction: gate.min_stand_all_limb_support_fraction ?? null,
    maxStandTouchdownRate: gate.max_stand_touchdown_rate ?? null,
    minFollowEpisodes: gate.min_follow_episodes ?? null,
    minFollowCommandEpisodes: gate.min_follow_command_episodes ?? null,
    minFollowHorizonS: gate.min_follow_horizon_s ?? null,
    minFollowSurvivalLcb: gate.min_follow_survival_lcb ?? null,
    minFollowSuccessLcb: gate.min_follow_success_lcb ?? null,
    minFollowTrackingFraction: gate.min_follow_tracking_fraction ?? null,
    minFollowEventSettleFraction: gate.min_follow_event_settle_fraction ?? null,
    minFollowStopSettleFraction: gate.min_follow_stop_settle_fraction ?? null,
    minFollowTurnSettleFraction: gate.min_follow_turn_settle_fraction ?? null,
    minFollowCourseFraction: gate.min_follow_course_fraction ?? null,
    followCourseDistanceM: gate.follow_course_distance_m ?? null,
    minFollowReferenceDeltaLcb: gate.min_follow_reference_delta_lcb ?? null,
    gaitLimbs: gate.gait_limbs ?? null,
    gaitCriteria: declaredCriteria(gate, COMMAND_GAIT_CRITERIA),
    toleranceOverrides,
  };
}

function adaptHeadlineMetric(metric: RawHeadlineMetric): HeadlineMetric {
  return {
    key: metric.key,
    label: metric.label,
    value: metric.value,
    unit: metric.unit,
  };
}

function adaptDeliverable(deliverable: RawResultDeliverable): ResultDeliverable {
  return {
    stageId: deliverable.id,
    stageKey: deliverable.stage_key,
    label: deliverable.label,
    recipe: deliverable.recipe,
    gateKind: deliverable.gate_kind,
    certified: deliverable.certified,
    modelHash: deliverable.model_hash,
    replicationCount: deliverable.replication_count,
    certificationSeeds: deliverable.certification_seeds,
    provisional: deliverable.provisional,
    replicated: deliverable.replicated,
    headline: deliverable.headline.map(adaptHeadlineMetric),
  };
}

function adaptResult(result: RawResult): PublishedResult {
  return {
    summaryPath: result.summary_path,
    algorithm: result.algorithm,
    backend: result.backend,
    backendVersion: result.backend_version,
    date: result.date,
    hardware: result.hardware,
    seed: result.seed,
    parallelEnvironments: result.parallel_envs,
    totalTimesteps: result.total_timesteps,
    totalTrainingTime: result.total_training_time,
    finalAverageReward: result.final_avg_reward,
    maxAverageForwardVelocity: result.max_average_forward_velocity,
    provenance: {
      modelRevisionStatus: result.provenance.model_revision_status,
      verificationStatus: result.provenance.verification_status,
      evaluationEpisodes: result.provenance.evaluation_episodes,
      repositoryCommit: result.provenance.repository_commit,
      modelHash: result.provenance.model_hash,
      configHash: result.provenance.config_hash,
    },
    deliverables: result.deliverables.map(adaptDeliverable),
    primaryDeliverable: result.primary_deliverable,
    targetDeliverable: result.target_deliverable,
    stages: result.stages.map((stage) => ({
      id: stage.id,
      position: stage.position,
      number: stage.number,
      label: stage.label,
      recipe: stage.recipe,
      deliverable: stage.deliverable,
      name: stage.name,
      description: stage.description,
      timesteps: stage.timesteps,
      bestEvalReward: stage.best_eval_reward,
      selectedModelReward: stage.selected_model_reward,
      finalEvalReward: stage.final_eval_reward,
      averageForwardVelocity: stage.avg_forward_vel,
      averageEpisodeLength: stage.avg_episode_length,
      successRate: stage.mean_success_rate,
      courseEligibleStarts: stage.course_eligible_starts ?? null,
      courseCompletions: stage.course_completions ?? null,
      trainingTime: stage.training_time,
      passed: stage.stage_passed,
      gateKind: stage.gate_kind,
      currentGateKind: stage.current_gate_kind,
      gateRetired: stage.gate_retired,
    })),
  };
}

function adaptSpecies(raw: RawSpecies): Species {
  const historicalResults = raw.historical_results.map(adaptResult);
  return {
    species: raw.species,
    embodiment: raw.embodiment,
    speciesName: raw.species_display_name,
    name: raw.display_name,
    tagline: raw.tagline,
    observationDim: raw.environment.observation_dim,
    actionDim: raw.environment.action_dim,
    actuators: raw.environment.action_dim,
    gait: raw.gait,
    specialty: raw.specialty,
    environmentEntrypoint: raw.environment.entrypoint,
    trainingNotebooks: raw.training_notebooks,
    model: {
      path: raw.model.path,
      nq: raw.model.nq,
      nv: raw.model.nv,
      nu: raw.model.nu,
      dynamicMassKg: raw.model.dynamic_mass_kg,
      plantContract: {
        bundleSha256: raw.model.plant_contract.bundle_sha256,
        sourceClosureSha256: raw.model.plant_contract.source_closure_sha256,
        policyInterface: {
          schema: raw.model.plant_contract.policy_interface.schema,
          revision: raw.model.plant_contract.policy_interface.revision,
          sha256: raw.model.plant_contract.policy_interface.sha256,
          observationSchema: raw.model.plant_contract.policy_interface.observation_schema,
        },
        physics: raw.model.plant_contract.physics,
        visual: raw.model.plant_contract.visual,
      },
    },
    successMetrics: raw.success_metrics.map(adaptSuccessMetric),
    deliverableMetrics: raw.deliverable_metrics.map(adaptDeliverableMetric),
    stages: raw.stages.map((stage) => ({
      id: stage.id,
      position: stage.position,
      number: stage.number,
      label: stage.label,
      name: stage.name,
      title: stage.title,
      description: stage.description,
      configPath: stage.config_path,
      timesteps: stage.timesteps,
      deliverable: stage.deliverable,
      warmStartFrom: stage.warm_start_from,
      recipe: stage.recipe,
      certificationSeeds: stage.certification_seeds,
      advancementGate: {
        gateKind: stage.advancement_gate.gate_kind,
        pendingGateKind: stage.advancement_gate.pending_gate_kind,
        minAverageReward: stage.advancement_gate.min_avg_reward,
        minAverageEpisodeLength: stage.advancement_gate.min_avg_episode_length,
        minAverageForwardVelocity: stage.advancement_gate.min_avg_forward_velocity,
        minFullHorizonFraction: stage.advancement_gate.min_full_horizon_fraction,
        maxUnsupportedDuty: stage.advancement_gate.max_unsupported_duty,
        maxUnsupportedDutyUcb: stage.advancement_gate.max_unsupported_duty_ucb,
        minRecoverySuccessLcb: stage.advancement_gate.min_recovery_success_lcb,
        minPairedSuccessDeltaLcb: stage.advancement_gate.min_paired_success_delta_lcb,
        recoveryTRecoverSteps: stage.advancement_gate.recovery_t_recover_steps,
        recoveryDwellSteps: stage.advancement_gate.recovery_dwell_steps,
        minCleanStanceLcb: stage.advancement_gate.min_clean_hold_lcb ?? null,
        settleSteps: stage.advancement_gate.settle_steps ?? null,
        minAverageRewardStatueRatio: stage.advancement_gate.min_avg_reward_statue_ratio ?? null,
        maxHopOrFallEpisodes: stage.advancement_gate.max_hop_or_fall_episodes ?? null,
        stanceEpisodeCriteria: adaptStanceEpisodeCriteria(stage.advancement_gate),
        commandTracking: adaptCommandTrackingGate(stage.advancement_gate),
        minEvaluationEpisodes: stage.advancement_gate.min_eval_episodes,
        requiredConsecutive: stage.advancement_gate.required_consecutive,
      },
      video: stage.video === null ? null : {
        path: stage.video.path,
        algorithm: stage.video.algorithm,
        backend: stage.video.backend,
        backendVersion: stage.video.backend_version,
        modelRevisionStatus: stage.video.model_revision_status,
        verificationStatus: stage.video.verification_status,
        repositoryCommit: stage.video.repository_commit,
        modelHash: stage.video.model_hash,
        configHash: stage.video.config_hash,
      },
    })),
    historicalResults,
    featuredResult: historicalResults[0] ?? null,
  };
}

/** Poster image generated from the video's first frame (static/img/posters). */
export function posterFor(video: string): string {
  return video.replace('/videos/', '/img/posters/').replace('.mp4', '.jpg');
}

export function backendLabel(backend: TrainingBackend): string {
  return backend === 'stable-baselines3' ? 'Stable-Baselines3' : 'JAX/MJX';
}

export function successMetricForBackend(species: Species, backend: TrainingBackend) {
  const metric = species.successMetrics.find((candidate) => candidate.backends.includes(backend));
  if (!metric) throw new Error(`Generated catalog is missing ${backend} success semantics for ${species.species}/${species.embodiment}`);
  return metric;
}

/** The certified primary deliverable of a result, or null for one without deliverables (a retired ladder summary). */
export function primaryDeliverableOf(result: PublishedResult): ResultDeliverable | null {
  if (result.deliverables.length === 0) return null;
  const primary = result.deliverables.find((deliverable) => deliverable.stageKey === result.primaryDeliverable);
  if (!primary) {
    throw new Error(`Published result ${result.summaryPath} names no primary among its deliverables`);
  }
  return primary;
}

/** A headline metric's value in its unit: 97% / 3.47 m/s / 0.02, or a dash when unrecorded. */
export function formatHeadlineValue(metric: HeadlineMetric): string {
  if (metric.value === null) return '—';
  if (metric.unit === 'percent') return `${Math.round(metric.value * 100)}%`;
  if (metric.unit === 'm/s') return `${metric.value.toFixed(2)} m/s`;
  return metric.value.toFixed(2);
}

/**
 * The one statistic that headlines a published result on the landing page.
 *
 * A schema-4 result headlines its primary deliverable's first gate-kind
 * metric (a locomote stage its velocity; hold and recover name the metric with no
 * value until a later phase — decisions D-A9 and D-B15), and a provisional
 * primary — fewer certifying runs than the current config's
 * certification_seeds — says so with its count (plan §4.5, decision D-B11),
 * so a one-seed pass never headlines as settled.  A result without
 * deliverables headlines the fastest stage velocity it reports; the catalog
 * publishes none since decision D-D63 retired the schema-2 ladder summaries,
 * whose stage-3 "Task success" headline left with the hunt nodes (decision
 * D-D59).
 */
export function headlineFor(result: PublishedResult): {label: string; value: string} {
  const primary = primaryDeliverableOf(result);
  if (primary === null) {
    return {
      label: 'Max. avg. forward velocity',
      value: result.maxAverageForwardVelocity === null ? '—' : `${result.maxAverageForwardVelocity.toFixed(2)} m/s`,
    };
  }
  const provisional = primary.provisional
    ? ` (provisional, ${primary.replicationCount} of ${primary.certificationSeeds} seeds)`
    : '';
  const metric = primary.headline[0];
  if (metric === undefined) {
    return {label: `${primary.recipe ?? primary.stageId} headline`, value: `—${provisional}`};
  }
  const label = metric.label.charAt(0).toUpperCase() + metric.label.slice(1);
  return {label, value: `${formatHeadlineValue(metric)}${provisional}`};
}

/** Every model of the catalog, in manifest order (species display order, then embodiment). */
export const ALL_MODELS: Species[] = catalog.models.map(adaptSpecies);

/** The model named exactly by its species ID and embodiment; anything else is a build error (decision D-D33). */
export function requireModel(species: string, embodiment: string): Species {
  const model = ALL_MODELS.find((entry) => entry.species === species && entry.embodiment === embodiment);
  if (!model) throw new Error(`Generated catalog is missing model: ${species}/${embodiment}`);
  return model;
}
