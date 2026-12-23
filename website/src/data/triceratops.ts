import type {RobotVersionList} from '@site/src/components/RobotVersions';

const repo = 'https://github.com/mesozoic-labs/mesozoic-labs';
const build = `${repo}/blob/7bfeef5334d0d7484e5428f1b77d2d1847d35c8c/hardware/triceratops_build`;
const concept = `${repo}/blob/84a13e1e7729ff4e92f1376db6464975836b3bcc/hardware/triceratops_design_study`;
const capsuleBuild = `${repo}/blob/0a4ce5e9c60ccfabbd7f77110082a73e4744b01d/hardware/triceratops_build`;
export const capsuleRenderNotes = `${capsuleBuild}/renders/README.md`;
export const capsuleSideImage = '/img/animals/triceratops-60cm-capsule-side-2026-11-22.jpg';
export const sizeReport = `${build}/sim/REPORT_60CM.md`;
export const anatomicalStudy = `${repo}/blob/main/examples/triceratops_horridus/README.md`;

export const triceratopsVersions: RobotVersionList = [
  {
    slug: '60-cm',
    modelId: 'triceratops-60cm-capsule',
    label: '60 cm',
    name: 'Current design',
    studyLabel: 'Current design · Capsule soles',
    title: 'The 60 cm Triceratops design',
    description: 'The selected design stands 60 cm at the frill and measures 1.2 m from horn tip to tail tip. On 22 November the lab selected rounded capsule soles. The walking and ramp results below used the preceding foot design. The Q3 2027 target is to assemble the four-legged robot and demonstrate a physical walk.',
    image: capsuleSideImage,
    alt: 'Side view of the standing 60 cm Triceratops robot on its rounded capsule soles in simulation',
    caption: 'Simulation still · Standing on capsule soles, 22 November 2026',
    darkPlate: true,
    facts: [
      {label: 'Target mass', value: 'About 12 kg. The model shown has a simulated mass of 12.7 kg.'},
      {label: 'Next physical test', value: 'One foreleg on the bench.'},
    ],
    source: {label: 'See the capsule-sole model and render notes', href: capsuleRenderNotes},
    studies: [
      {
        label: 'Locomotion · Learned controller',
        title: 'Learning to trot',
        description: 'With the speed set to 0.25 m/s, the learned controller reached 0.238 m/s. The feet cycled in diagonal pairs about 2.4 times a second. The left hind knee averaged 1.10 times its modeled continuous torque rating.',
        href: `${build}/rl/analytics/results/pipe1/gait_report.md`,
        linkLabel: 'Read the gait report',
      },
      {
        label: 'Locomotion · Model-based controller',
        title: 'Testing the trot',
        description: 'Across 40 flat-floor trials, the robot stayed upright and traveled at 0.247–0.254 m/s.',
        href: `${build}/walk/results/walk60_2026-11-19/RESULTS.md`,
        linkLabel: 'Read the trial results',
      },
      {
        label: 'Robustness · Model-based controller',
        title: 'Climbing a ramp',
        description: 'A separate test on a 5° ramp reduced its speed by 27%.',
        href: `${build}/walk/results/sweep_walk60/summary_walk60.md`,
        linkLabel: 'Read the ramp and delay results',
      },
      {
        label: 'Simulation · Training pipeline',
        title: 'The robot model',
        description: 'The design, with the 128 mm upper foreleg, is also a robot model in the lab’s training pipeline: twelve leg servos, set up to learn to stand and then to walk on command. Its first hold training (two seeds, November 2026) did not pass its checks: the policies stepped in place instead of standing still. A second round with adjusted settings follows.',
        href: '/animals/triceratops_horridus',
        linkLabel: 'Open the robot model page',
      },
    ],
  },
  {
    slug: '75-cm',
    modelId: 'triceratops-concept',
    label: '75 cm',
    name: 'Earlier concept',
    studyLabel: 'Earlier design · Stance study',
    title: 'The 75 cm concept',
    description: 'The first study paired the adult reference with a 1.5 m long robot. Twelve leg drives support the chassis, with separate servos for the neck and tail.',
    image: '/img/animals/triceratops-concept.webp',
    alt: 'The earlier Triceratops robot with an open chassis, a mechanical neck and four load-bearing legs',
    caption: 'MuJoCo still · 15 kg mechanical concept in its neutral pose',
    facts: [
      {label: 'Model height', value: '75 cm at the frill.'},
      {label: 'Foot spacing', value: '65 cm between the front and rear feet.'},
    ],
    source: {label: 'Open the design study', href: `${repo}/pull/669`},
    studies: [
      {
        label: 'Stance',
        title: 'Stand on four feet',
        description: 'With its joints set to their neutral positions, the 75 cm robot stood on all four feet for three seconds in MuJoCo.',
        href: `${concept}/models/README.md#what-has-been-exercised`,
        linkLabel: 'Read the stance study',
      },
    ],
  },
];
