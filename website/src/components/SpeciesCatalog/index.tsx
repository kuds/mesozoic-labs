import React from 'react';
import {
  backendLabel,
  successMetricForBackend,
  type HeadlineMetric,
  type PublishedResult,
  type ResultDeliverable,
  type ResultStage,
  type Species,
  type SpeciesStage,
} from '@site/src/data/species';

function formatMillions(value: number): string {
  return `${(value / 1_000_000).toLocaleString(undefined, {maximumFractionDigits: 1})}M`;
}

function formatNumber(value: number | null, digits = 2): string {
  return value === null ? '—' : value.toFixed(digits);
}

function formatPercent(value: number | null): string {
  return value === null ? '—' : `${(value * 100).toFixed(1)}%`;
}

function formatCourse(stage: ResultStage): string {
  const starts = stage.courseEligibleStarts;
  const rate = formatPercent(stage.successRate);
  if (starts === null) return stage.successRate === null ? '—' : `legacy ${rate} (eligibility unrecorded)`;
  if (starts === 0) return '— (0 eligible starts)';
  return `${stage.courseCompletions}/${starts} (${rate})`;
}

function resultLabel(result: PublishedResult): string {
  return `${result.algorithm} · ${backendLabel(result.backend)} · ${result.date}`;
}

function provenanceLabel(result: PublishedResult): string {
  const model = result.provenance.modelRevisionStatus === 'historical' ? 'Historical model' : 'Current model';
  const verification = result.provenance.verificationStatus === 'verified' ? 'verified' : 'unverified';
  const episodes = result.provenance.evaluationEpisodes === null
    ? 'evaluation episode count not recorded'
    : `${result.provenance.evaluationEpisodes} evaluation episodes`;
  const backend = result.backendVersion === null
    ? `${backendLabel(result.backend)} (version not recorded)`
    : `${backendLabel(result.backend)} ${result.backendVersion}`;
  return `${model} · ${verification} · ${episodes} · ${backend}`;
}

function formatVerdict(stage: ResultStage): string {
  // A verdict earned under a gate the species no longer declares -- or under
  // no recorded gate, which every pre-provenance summary is -- reads as a
  // pass/fail of that RETIRED gate, never as a bare "Yes" beneath the current
  // gate's description (same rule as _format_verdict in species_catalog.py).
  if (stage.passed === null) return '—';
  if (!stage.gateRetired) return stage.passed ? 'Yes' : 'No';
  const gate = stage.gateKind ?? 'reward gate';
  return `${stage.passed ? 'passed' : 'failed'} retired gate (${gate})`;
}

/** `1 — Hold` / `recover — Recover`: the label the tables address a stage by (_stage_heading). */
function stageHeading(stage: SpeciesStage): string {
  return `${stage.label} — ${stage.title}`;
}

/** The behavior label a stage belongs to, tagged when its checkpoint is published (_format_recipe). */
function formatRecipe(stage: SpeciesStage): string {
  if (stage.recipe === null) return '—';
  return stage.deliverable ? `${stage.recipe} (deliverable)` : stage.recipe;
}

/** The parent row's heading, or a dash for a root node (_format_warm_start). */
function formatWarmStart(stage: SpeciesStage, headings: Map<string, string>): string {
  if (stage.warmStartFrom === null) return '—';
  const heading = headings.get(stage.warmStartFrom);
  if (heading === undefined) {
    // The stage manifest only accepts edges to declared earlier entries, so
    // this is a catalog bug, not a manifest error.
    throw new Error(`stage ${stage.id} warm-starts from ${stage.warmStartFrom}, which the species does not list`);
  }
  return heading;
}

/** `clean hold episodes 96.7%` / `unsupported duty 95% UCB not recorded` (_format_headline_metric, D-A9). */
function formatHeadlineMetric(metric: HeadlineMetric): string {
  if (metric.value === null) return `${metric.label} not recorded`;
  if (metric.unit === 'percent') return `${metric.label} ${formatPercent(metric.value)}`;
  if (metric.unit === 'm/s') return `${metric.label} ${metric.value.toFixed(2)} m/s`;
  return `${metric.label} ${formatNumber(metric.value)}`;
}

function formatCertification(deliverable: ResultDeliverable, primary: boolean): string {
  const status = deliverable.replicated ? 'replicated' : deliverable.certified ? 'certified' : 'not certified';
  return primary ? `${status}, primary` : status;
}

function formatReplication(d: ResultDeliverable): string {
  // Mirrors _format_replication in species_catalog.py: the count AND the
  // current config's certification_seeds are always rendered, and a count
  // below the bar is labelled provisional (plan §4.5, decision D-B11);
  // test_website_replication_formatter_mirrors_python pins the phrases.
  const runs = `${d.replicationCount} run${d.replicationCount === 1 ? '' : 's'}`;
  const seeds = `${d.certificationSeeds} seed${d.certificationSeeds === 1 ? '' : 's'}`;
  return `${runs} of ${seeds}${d.provisional ? '; provisional' : ''}`;
}

export function SpeciesSpecifications({species}: {species: Species}): React.JSX.Element {
  const plant = species.model.plantContract;
  return (
    <>
      <h2>Generated specifications</h2>
      <p>
        These values are generated from the environment and compiled MJCF model. “Dynamic mass” is a simulator
        property, not an anatomical weight estimate.
      </p>
      <table aria-label="Generated specifications">
        <tbody>
          <tr><th scope="row">Gait</th><td>{species.gait}</td></tr>
          <tr><th scope="row">Observation dimension</th><td>{species.observationDim}</td></tr>
          <tr><th scope="row">Action dimension / actuators</th><td>{species.actionDim}</td></tr>
          <tr><th scope="row">Generalized coordinates (nq)</th><td>{species.model.nq}</td></tr>
          <tr><th scope="row">Generalized velocities (nv)</th><td>{species.model.nv}</td></tr>
          <tr><th scope="row">Compiled dynamic model mass</th><td>{species.model.dynamicMassKg.toFixed(1)} kg</td></tr>
          <tr>
            <th scope="row">Plant contract revisions</th>
            <td>
              Policy r{plant.policyInterface.revision} · physics r{plant.physics.revision} · visual r{plant.visual.revision}
            </td>
          </tr>
          <tr><th scope="row">Model</th><td><code>{species.model.path}</code></td></tr>
        </tbody>
      </table>
    </>
  );
}

export function SpeciesStages({species}: {species: Species}): React.JSX.Element {
  const headings = new Map<string, string>(species.stages.map((stage) => [stage.id, stageHeading(stage)]));
  return (
    <>
      <h2>Current curriculum configuration</h2>
      <p>
        These budgets and pass criteria come from the current training settings and may differ from earlier runs.
        A stage can exhaust its budget without passing. The recipe identifies the behavior being trained.
        The warm-start column shows which stage supplies the starting checkpoint.
      </p>
      <table aria-label="Current curriculum configuration">
        <thead>
          <tr>
            <th scope="col">Stage</th>
            <th scope="col">Recipe</th>
            <th scope="col">Warm-start from</th>
            <th scope="col">Objective</th>
            <th scope="col">SB3 configured budget</th>
            <th scope="col">Stage pass criteria</th>
          </tr>
        </thead>
        <tbody>
          {species.stages.map((stage) => (
            <tr key={stage.id}>
              <th scope="row">{stageHeading(stage)}</th>
              <td>{formatRecipe(stage)}</td>
              <td>{formatWarmStart(stage, headings)}</td>
              <td>{stage.description}</td>
              <td>{formatMillions(stage.timesteps)}</td>
              <td>{stage.passCriteria}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <h3>Backend-specific task-success semantics</h3>
      <ul>
        {species.successMetrics.map((metric) => (
          <li key={metric.backends.join('-')}>
            <strong>{metric.backends.map(backendLabel).join(' / ')} — {metric.label}:</strong>{' '}
            {metric.definition}
          </li>
        ))}
      </ul>
      <h3>Per-deliverable success semantics</h3>
      <ul>
        {species.deliverableMetrics.map((metric) => (
          <li key={`${metric.stageId}-${metric.backends.join('-')}`}>
            <strong>
              {metric.deliverable} ({headings.get(metric.stageId) ?? metric.stageId}) ·{' '}
              {metric.backends.map(backendLabel).join(' / ')} — {metric.label}:
            </strong>{' '}
            {metric.definition}
          </li>
        ))}
      </ul>
    </>
  );
}

export function PublishedResults({species}: {species: Species}): React.JSX.Element {
  return (
    <>
      <h2>Published run summaries</h2>
      <p>
        These are historical experiment records. A result is not evidence for the current model revision unless its
        provenance is explicitly marked current and verified.
      </p>
      {species.historicalResults.length === 0 && <p>No run summary has been published for this model.</p>}
      {species.historicalResults.map((result) => (
        <section key={result.summaryPath}>
          <h3>{resultLabel(result)}</h3>
          <p><strong>Provenance:</strong> {provenanceLabel(result)}</p>
          <table aria-label={`Stage results for ${resultLabel(result)}`}>
            <thead>
              <tr>
                <th scope="col">Stage</th>
                <th scope="col">Trained steps</th>
                <th scope="col">Peak training eval reward</th>
                <th scope="col">Selected reward</th>
                <th scope="col">Final forward velocity</th>
                <th scope="col">Final course completions / eligible starts</th>
                <th scope="col">Stage gate passed</th>
              </tr>
            </thead>
            <tbody>
              {result.stages.map((stage) => (
                <tr key={stage.id}>
                  <th scope="row">{stage.label} — {stage.id === 'hold' ? 'Hold' : stage.name.replace('_', ' ')}</th>
                  <td>{formatMillions(stage.timesteps)}</td>
                  <td>{formatNumber(stage.bestEvalReward)}</td>
                  <td>{formatNumber(stage.selectedModelReward)}</td>
                  <td>{stage.averageForwardVelocity === null ? '—' : `${stage.averageForwardVelocity.toFixed(2)} m/s`}</td>
                  <td>{formatCourse(stage)}</td>
                  <td>{formatVerdict(stage)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <h4>Deliverables</h4>
          <table aria-label={`Deliverables for ${resultLabel(result)}`}>
            <thead>
              <tr>
                <th scope="col">Deliverable</th>
                <th scope="col">Behavior</th>
                <th scope="col">Status</th>
                <th scope="col">Gate</th>
                <th scope="col">Runs</th>
                <th scope="col">Headline</th>
              </tr>
            </thead>
            <tbody>
              {result.deliverables.map((deliverable) => (
                <tr key={deliverable.stageId}>
                  <th scope="row">{deliverable.label} — {deliverable.stageId}</th>
                  <td>{deliverable.recipe ?? deliverable.stageId}</td>
                  <td>{formatCertification(deliverable, deliverable.stageKey === result.primaryDeliverable.stageKey)}</td>
                  <td>{deliverable.gateKind ?? 'not recorded'}</td>
                  <td>{formatReplication(deliverable)}</td>
                  <td>
                    {deliverable.headline.length === 0 ? '—' : deliverable.headline.map(formatHeadlineMetric).join('; ')}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p>
            <strong>Current {backendLabel(result.backend)} definition for this task label:</strong>{' '}
            {successMetricForBackend(species, result.backend).definition}
          </p>
        </section>
      ))}
    </>
  );
}

export default function SpeciesCatalog({species}: {species: Species}): React.JSX.Element {
  return (
    <>
      <SpeciesSpecifications species={species} />
      <SpeciesStages species={species} />
      <PublishedResults species={species} />
    </>
  );
}
