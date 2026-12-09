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
    length: 12,
    source: 'https://github.com/kuds/mesozoic-labs/blob/9349cd563acdfd779f3df1d853434742178623e5/docs/reviews/TREX_ANATOMICAL_REVIEW_2026_11.md#walking-and-overall-motion',
    label: 'Mesozoic Labs adult reference',
  },
};
