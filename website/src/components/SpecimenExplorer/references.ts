import * as THREE from 'three';

/** A standing figure with its soles at zero and the crown of its head at 1.70 m. */
export function makePerson(): THREE.Group {
  const person = new THREE.Group();
  const material = new THREE.MeshStandardMaterial({color: '#497789', roughness: 0.85});
  const sphere = new THREE.SphereGeometry(1, 16, 12);

  function ellipsoid(x: number, y: number, z: number, width: number, height: number, depth: number) {
    const mesh = new THREE.Mesh(sphere, material);
    mesh.position.set(x, y, z);
    mesh.scale.set(width, height, depth);
    person.add(mesh);
  }

  function limb(start: THREE.Vector3, end: THREE.Vector3, radius: number) {
    const axis = end.clone().sub(start);
    const capsule = new THREE.CapsuleGeometry(radius, axis.length(), 4, 12);
    const mesh = new THREE.Mesh(capsule, material);
    mesh.position.copy(start).addScaledVector(axis, 0.5);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), axis.normalize());
    person.add(mesh);
  }

  ellipsoid(0, 1.58, 0, 0.087, 0.12, 0.095);
  ellipsoid(0, 1.46, 0, 0.062, 0.075, 0.062);
  ellipsoid(0, 1.24, 0, 0.20, 0.24, 0.115);
  ellipsoid(0, 1.03, 0, 0.15, 0.17, 0.10);
  ellipsoid(0, 0.88, 0, 0.165, 0.14, 0.11);
  for (const side of [-1, 1]) {
    const shoulder = new THREE.Vector3(side * 0.18, 1.37, 0);
    const elbow = new THREE.Vector3(side * 0.235, 1.12, -0.012);
    const hand = new THREE.Vector3(side * 0.245, 0.86, 0.045);
    limb(shoulder, elbow, 0.055);
    limb(elbow, hand, 0.042);
    ellipsoid(hand.x, 0.83, hand.z, 0.04, 0.07, 0.039);
    const hip = new THREE.Vector3(side * 0.086, 0.84, 0);
    const knee = new THREE.Vector3(side * 0.10, 0.48, 0.015);
    const ankle = new THREE.Vector3(side * 0.113, 0.095, 0);
    limb(hip, knee, 0.08);
    limb(knee, ankle, 0.056);
    ellipsoid(ankle.x, 0.06, 0.041, 0.060, 0.060, 0.117);
  }
  return person;
}

export function makeMetreCube(): THREE.Group {
  const cube = new THREE.Group();
  const geometry = new THREE.BoxGeometry(1, 1, 1);
  const block = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({color: '#bf966c', roughness: 0.95}));
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geometry), new THREE.LineBasicMaterial({color: '#755d47'}));
  block.position.y = edges.position.y = 0.5;
  cube.add(block, edges);
  return cube;
}
