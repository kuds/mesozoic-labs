import {load, readSource} from './load-typescript.mjs';

export const CATALOG = JSON.parse(readSource('data/species.generated.json'));
export const {ALL_MODELS, requireModel} = load('data/species.ts', {'./species.generated.json': {default: CATALOG}});
