import {ALL_MODELS, type Species} from './species';

export interface Animal {
  slug: string;
  name: string;
  scientificName: string;
  summary: string;
  image: string;
  models: Species[];
  /** Habitat of the animal, independent of the medium used for its experiment. */
  habitat: 'marine' | 'terrestrial' | null;
}

const speciesNotes: Record<string, Pick<Animal, 'habitat' | 'summary'>> = {
  allosaurus_fragilis: {
    habitat: 'terrestrial',
    summary: 'A long tail balances a crested skull as three forward toes spread the load on each foot.',
  },
  velociraptor_mongoliensis: {
    habitat: 'terrestrial',
    summary: 'Balance on two feet and run, with the sickle claw on each foot held clear of the ground.',
  },
  tyrannosaurus_rex: {
    habitat: 'terrestrial',
    summary: 'A heavy tail balances the skull as the model stands, recovers from pushes, and walks.',
  },
  brachiosaurus_altithorax: {
    habitat: 'terrestrial',
    summary: 'Four supporting legs carry the body while a long, articulated neck holds the head high.',
  },
  dibothrosuchus_elaphros: {
    habitat: 'terrestrial',
    summary: 'A small crocodylomorph stands and walks on upright limbs, its narrow snout held ahead.',
  },
  compsognathus_longipes: {
    habitat: 'terrestrial',
    summary: 'An anatomical model and a robot take on the same challenges of standing, recovering from pushes and walking.',
  },
  triceratops_horridus: {
    habitat: 'terrestrial',
    summary: 'The full-size anatomical model and the 60 cm twelve-servo robot each train to stand and walk.',
  },
};

export function animalModelImage(model: Species): string {
  // Keep the adult study's public media URLs when showing its registered model.
  if (model.species === 'triceratops_horridus' && model.embodiment === 'anatomical') {
    return '/img/animals/triceratops-anatomical.webp';
  }
  return '/img/animals/' + model.species + '-' + model.embodiment + '.webp';
}

export const STEGOSAURUS: Animal = {
  slug: 'stegosaurus',
  name: 'Stegosaurus',
  scientificName: 'Stegosaurus stenops',
  summary: 'Watch a slow, four-beat walk and see how the short forefeet and long, cushioned hindfeet share the load.',
  image: '/img/animals/stegosaurus_stenops-anatomical.webp',
  models: [],
  habitat: 'terrestrial',
};

export const KEUPPIA: Animal = {
  slug: 'keuppia_levante',
  name: 'Keuppia',
  scientificName: 'Keuppia levante',
  habitat: 'marine',
  summary: 'Watch three tendons curl one arm of a 31.6 cm octopus robot concept on a simulated tabletop.',
  image: '/img/animals/keuppia_levante-robot.webp',
  models: [],
};

export const NANAIMOTEUTHIS: Animal = {
  slug: 'nanaimoteuthis_haggarti',
  name: 'Nanaimoteuthis',
  scientificName: 'Nanaimoteuthis haggarti',
  habitat: 'marine',
  summary: 'Follow an 8 m finned octopus model as it swims mantle-first and turns in simulated seawater.',
  image: '/img/animals/nanaimoteuthis_haggarti-anatomical.webp',
  models: [],
};

const standalone: Animal[] = [
  KEUPPIA,
  NANAIMOTEUTHIS,
  {
    slug: 'triceratops',
    name: 'Triceratops',
    scientificName: 'Triceratops horridus',
    summary: 'An adult anatomical reference and two robot designs share a four-legged stance beneath the frill.',
    image: '/img/animals/triceratops-anatomical.webp',
    models: [],
    habitat: 'terrestrial',
  },
  STEGOSAURUS,
];

const byProfileSlug = new Map(standalone.map(animal => [animal.slug, animal]));
for (const model of ALL_MODELS) {
  const existing = byProfileSlug.get(model.species);
  if (existing) {
    existing.models.push(model);
  } else {
    const [name, ...epithets] = model.speciesName.split(' ');
    byProfileSlug.set(model.species, {
      slug: model.species,
      name,
      scientificName: [name, ...epithets.map((epithet) => epithet.toLowerCase())].join(' '),
      summary: speciesNotes[model.species]?.summary ?? model.specialty,
      image: animalModelImage(model),
      models: [model],
      habitat: speciesNotes[model.species]?.habitat ?? null,
    });
  }
}

export const ANIMALS = [...byProfileSlug.values()];

// A species can have both a curated profile and a separate training-model route.
// Curated profiles appear first and are the entry points for the collection.
const byScientificName = new Map<string, Animal>();
for (const animal of ANIMALS) {
  const name = animal.scientificName.toLowerCase();
  if (!byScientificName.has(name)) byScientificName.set(name, animal);
}
export const ANIMAL_COLLECTION = [...byScientificName.values()].sort((a, b) =>
  a.name.localeCompare(b.name, 'en') || a.scientificName.localeCompare(b.scientificName, 'en'),
);
