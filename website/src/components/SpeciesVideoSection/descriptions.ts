// Describe each silent recording independently of the current training objective.
const descriptions: Readonly<Record<string, string>> = {
  '/videos/brachiosaurus_altithorax_anatomical_ppo_stage1_best.mp4':
    'The Brachiosaurus model lowers its head from high overhead to below its shoulders. Its legs gradually spread apart and its body sinks slightly.',
  '/videos/brachiosaurus_altithorax_anatomical_ppo_stage2_best.mp4':
    'The Brachiosaurus model strides forward on all fours, repeatedly dipping and raising its long neck. A green sphere recedes behind it.',
  '/videos/tyrannosaurus_rex_anatomical_ppo_stage1_best.mp4':
    'The Tyrannosaurus model raises its head and lowers its tail. It stays upright in place with slightly bent knees.',
  '/videos/tyrannosaurus_rex_anatomical_ppo_stage2_best.mp4':
    'The Tyrannosaurus model takes alternating strides, bobbing its head as it passes a red sphere and continues forward.',
  '/videos/velociraptor_mongoliensis_anatomical_ppo_stage1_best.mp4':
    'The Velociraptor model starts with its tail high and head low. It spreads its feet, levels its body and holds that stance before lifting its head.',
  '/videos/velociraptor_mongoliensis_anatomical_ppo_stage2_best.mp4':
    'The Velociraptor model lowers its tail and takes quick, short steps forward with its head and tail nearly level.',
};

export function trainingVideoDescription(path: string): string | undefined {
  return descriptions[path];
}
