// Reference lengths in metres for displaying reduced-scale anatomical models at estimated life size.
export const LIFE_SIZE: Readonly<Record<string, {length: number; source: string; label: string}>> = {
  'brachiosaurus_altithorax-anatomical': {
    length: 20,
    source: 'https://doi.org/10.1671/039.029.0309',
    label: 'Approximate horizontal span of the reconstructed pose, Taylor (2009), fig. 7',
  },
  'compsognathus_longipes-anatomical': {
    length: 1.4,
    source: 'https://doi.org/10.1671/0272-4634(2006)26%5B879%3AAROCFT%5D2.0.CO%3B2',
    label: 'Canjuers specimen, Peyer (2006)',
  },
  'tyrannosaurus_rex-anatomical': {
    length: 12.17,
    source: 'https://github.com/mesozoic-labs/mesozoic-labs/blob/main/docs/reviews/TREX_ADULT_PROPORTIONS_2026_12.md',
    label: 'Mesozoic Labs reconstruction of an adult the size of FMNH PR 2081 (Sue), straight from snout to tail tip',
  },
};
