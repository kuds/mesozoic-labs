// Check the animal pages' museum labels against the generated catalog.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {CATALOG, requireModel} from './catalog.mjs';
import {load, readSource} from './load-typescript.mjs';

const {INTERPRETATIONS, studyLabel} = load('components/AnimalPage/interpretation.ts');
const modelOf = (species, embodiment) =>
  CATALOG.models.find((model) => model.species === species && model.embodiment === embodiment);
const COMPSOGNATHUS = INTERPRETATIONS.compsognathus_longipes;
const PAGE = readSource('components/AnimalPage/index.tsx');

test('a robot page shows the robot label of a stage and otherwise the species label', () => {
  assert.equal(studyLabel(COMPSOGNATHUS, 'robot', 'hold'), COMPSOGNATHUS.robot.studies.hold);
  assert.notEqual(COMPSOGNATHUS.robot.studies.hold, COMPSOGNATHUS.studies.hold);
  assert.equal(studyLabel(COMPSOGNATHUS, 'anatomical', 'hold'), COMPSOGNATHUS.studies.hold);
  // A stage the robot has no label for falls back to the species label, and a stage nobody labels to none
  // (the page then shows the stage's own title and description).
  assert.equal(COMPSOGNATHUS.robot.studies.recover, undefined);
  assert.deepEqual(studyLabel(COMPSOGNATHUS, 'robot', 'recover'), COMPSOGNATHUS.studies.recover);
  assert.equal(studyLabel(COMPSOGNATHUS, 'robot', 'no_such_stage'), undefined);
  assert.deepEqual(studyLabel(INTERPRETATIONS.allosaurus_fragilis, 'robot', 'hold'), INTERPRETATIONS.allosaurus_fragilis.studies.hold);
  assert.equal(studyLabel(undefined, 'robot', 'hold'), undefined);
  // The page reads every stage's label through it, with the model's embodiment.
  assert.match(PAGE, /const label = studyLabel\(study, model\.embodiment, stage\.id\);/);
  assert.doesNotMatch(PAGE, /study\?\.studies\[/);
});

test('a species label shown on a robot page drops its reference recording of the anatomical model', () => {
  // The T. rex locomote label carries the anatomical reference walk; a robot of the species with no locomote
  // label of its own shows the label's text and the robot stage's own video instead.
  const walk = INTERPRETATIONS.tyrannosaurus_rex.studies.locomote;
  assert.ok(walk.referenceRecording);
  assert.equal(studyLabel(INTERPRETATIONS.tyrannosaurus_rex, 'anatomical', 'locomote'), walk);
  // (Spread into this context: the label objects come from the vm context, with its own Object prototype.)
  assert.deepEqual({...studyLabel(INTERPRETATIONS.tyrannosaurus_rex, 'robot', 'locomote')}, {title: walk.title, description: walk.description});
});

test('every model shows each stage’s generated pass criteria unchanged', () => {
  for (const raw of CATALOG.models) {
    const model = requireModel(raw.species, raw.embodiment);
    for (const stage of raw.stages) {
      assert.equal(model.stages.find(row => row.id === stage.id).passCriteria, stage.pass_criteria, stage.config_path);
    }
  }
});

test('the catalog rejects blank criteria and results without a certified primary', () => {
  const model = structuredClone(CATALOG.models[0]);
  const read = () => load('data/species.ts', {'./species.generated.json': {default: {...CATALOG, models: [model]}}});
  model.historical_results = [{primary_deliverable: '1', deliverables: []}];
  assert.throws(read, /no certified primary deliverable/);
  model.historical_results[0].deliverables.push({stage_key: '1', certified: false, headline: []});
  assert.throws(read, /no certified primary deliverable/);
  model.historical_results = [];
  model.stages[0].pass_criteria = ' ';
  assert.throws(read, /missing pass criteria/);
});

test('the Allosaurus and Compsognathus robot labels describe the floor load check at six headings', () => {
  for (const [species, embodiment] of [['allosaurus_fragilis', 'anatomical'], ['compsognathus_longipes', 'robot']]) {
    const {description} = studyLabel(INTERPRETATIONS[species], embodiment, 'hold');
    const model = modelOf(species, embodiment);
    const gate = model.stages.find((stage) => stage.id === 'hold').advancement_gate;
    const {definition} = model.deliverable_metrics.find((metric) => metric.stage_id === 'hold');
    assert.equal(gate.gate_kind, 'hold_quality_heading/v1');
    assert.ok(gate.min_all_feet_support > 0);
    assert.ok(definition.includes(`at least ${100 * gate.min_foot_load_share}%`));
    assert.ok(definition.includes(`at least ${100 * gate.min_foot_load_share_windowed}% in every one-second block`));
    assert.equal(gate.max_unsupported_duty, null);
    assert.match(description, /six headings/);
    assert.match(description, /load .*both (feet|soles)/);
    assert.doesNotMatch(description, /due to be replaced|older check/);
  }
});

test('the Compsognathus robot stands on two soles with cosmetic toes', () => {
  const {title, description} = COMPSOGNATHUS.robot.studies.hold;
  assert.match(title + ' ' + description, /sole/);
  assert.doesNotMatch(description, /\bpads?\b|toes share/i);
  assert.match(description, /toes are surface detail and carry no weight/);
  assert.match(description, /floor/);
  assert.doesNotMatch(COMPSOGNATHUS.robot.studies.locomote.description, /hind/);
  // The robot has legs and no forelimbs: its page's support line says two legs, not two hind limbs.
  assert.match(PAGE, /model\.embodiment === 'robot' \? 'Two legs' : 'Two hind limbs'/);
});

test('the Compsognathus robot walk describes the command-driven walk it trains', () => {
  // configs/compsognathus_longipes/robot/locomote.toml (decision D-D62): one whole-episode command per trial, a
  // forward cruise on a heading within 15 degrees of the spawn's or, with stop_probability 0.15, a stand, judged by
  // command_tracking/v1's walk profile.
  const walk = modelOf('compsognathus_longipes', 'robot').stages.find((stage) => stage.id === 'locomote');
  assert.equal(walk.advancement_gate.gate_kind, 'command_tracking/v1');
  assert.equal(walk.advancement_gate.profile, 'walk');
  assert.match(walk.description, /follow a forward command, keeping its heading, and stand still on a zero command/);
  const {description} = COMPSOGNATHUS.robot.studies.locomote;
  assert.match(description, /one command/);
  assert.match(description, /commanded speed, holding a heading close to the one it starts on/);
  assert.match(description, /about one trial in seven, stand still/);
  assert.doesNotMatch(description, /move forward on its two feet/);
});

test('the Compsognathus push-recovery label describes the pushes both models get', () => {
  // configs/compsognathus_longipes/{anatomical,robot}/recover.toml: perturbation_direction = "uniform_horizontal"
  // (environments/shared/perturbation.py draws each push's heading uniformly on the horizontal circle) and
  // perturbation_interval = 2.0 s; the robot page shows this species label.
  const {description} = COMPSOGNATHUS.studies.recover;
  assert.match(description, /random horizontal direction, about every two seconds/);
  assert.doesNotMatch(description, /sideways|fore-and-aft/);
  assert.equal(studyLabel(COMPSOGNATHUS, 'robot', 'recover').description, description);
});

test('every robot model of the catalog has its own page text', () => {
  // Without it, the robot page shows the anatomical model's header (CONTRIBUTING.md, "Adding an embodiment").
  const robots = CATALOG.models.filter((model) => model.embodiment === 'robot');
  assert.ok(robots.length);
  for (const robot of robots) {
    const text = INTERPRETATIONS[robot.species]?.robot;
    assert.ok(text, `${robot.species} has a robot model but no robot entry in interpretation.ts`);
    for (const key of ['title', 'anatomy', 'alt', 'detailLabel', 'detail']) assert.ok(text[key], `${robot.species} robot: ${key}`);
  }
});

test('every label names a stage of a model of its species', () => {
  for (const [species, interpretation] of Object.entries(INTERPRETATIONS)) {
    const stages = CATALOG.models.filter((model) => model.species === species).flatMap((model) => model.stages);
    assert.ok(stages.length, `${species} has no model in the catalog`);
    for (const stageId of Object.keys(interpretation.studies)) {
      assert.ok(stages.some((stage) => stage.id === stageId), `${species}: no model has a stage ${stageId}`);
    }
    for (const stageId of Object.keys(interpretation.robot?.studies ?? {})) {
      const robot = modelOf(species, 'robot');
      assert.ok(robot, `${species} has robot labels but no robot model`);
      assert.ok(robot.stages.some((stage) => stage.id === stageId), `${species} robot: no stage ${stageId}`);
    }
  }
});

test('no robot text claims a result the robot has not published', () => {
  for (const [species, interpretation] of Object.entries(INTERPRETATIONS)) {
    const robot = modelOf(species, 'robot');
    if (!interpretation.robot || !robot || robot.historical_results.length) continue;
    const labels = Object.values(interpretation.robot.studies ?? {});
    for (const text of [interpretation.robot.title, interpretation.robot.anatomy, ...labels.flatMap((label) => [label.title, label.description])]) {
      assert.doesNotMatch(text, /certif|\bpass(es|ed)?\b|published|qualif/i, `${species} robot: ${text}`);
    }
    // The page header says what the robot is, not that it walks: no walk of it is published.
    for (const text of [interpretation.robot.title, interpretation.robot.anatomy]) {
      assert.doesNotMatch(text, /\bwalks\b|\bwalking\b/i, `${species} robot: ${text}`);
    }
  }
});
