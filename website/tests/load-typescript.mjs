import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import ts from 'typescript';

export function readSource(path) {
  return readFileSync(new URL('../src/' + path, import.meta.url), 'utf8');
}

/** Run a site module in an isolated context with only the imports supplied by the test. */
export function load(path, modules = {}, context = vm.createContext({})) {
  const {outputText} = ts.transpileModule(readSource(path), {
    fileName: path,
    compilerOptions: {module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX},
  });
  const exports = {};
  const run = vm.runInContext(`(function (exports, require) {${outputText}\n})`, context, {filename: path});
  run(exports, (name) => {
    assert.ok(Object.hasOwn(modules, name), `unexpected import ${name} in ${path}`);
    return modules[name];
  });
  return exports;
}
