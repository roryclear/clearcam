import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { defaultExerciseRegistry } from '../src/exercises/exercise-registry.mjs';
import { cameraSetupProfile } from '../src/tracking/framing-assistant.mjs';

// Make an absent feature fail the behavior assertions on the preceding commit.
// Broken imports inside the feature (and other errors) must still fail loudly.
const moduleUrl = new URL('../src/education/motion-lessons.mjs', import.meta.url);
const { motionLessonFor } = await import(moduleUrl.href).catch(error => {
  if (error.code === 'ERR_MODULE_NOT_FOUND' && error.url === moduleUrl.href) return {};
  throw error;
});

const cases = [
  ['shoulder-abduction', 'Shoulder Abduction', 'Frontal', 'front', /supraspinatus/i],
  ['shoulder_flexion', 'Shoulder Flexion', 'Sagittal', 'side', /anterior deltoid/i],
  ['sit_to_stand', 'Sit-to-Stand', 'Sagittal', 'side', /quadriceps/i],
  ['single_leg_balance', 'Single-Leg Balance', 'Frontal', 'front', /gluteus medius/i],
];

// A missing section or swapped motion record would leave the panel incomplete or misleading.
for (const [id, title, plane, view, tissue] of cases) {
  test(`${title} resolves to a complete, motion-specific lesson`, () => {
    const lesson = motionLessonFor?.(id);
    assert.ok(lesson, `No education lesson for ${id}`);
    assert.equal(lesson.title, title);
    assert.equal(lesson.plane.startsWith(plane), true);
    assert.match(lesson.tissues, tissue);
    for (const field of ['joints', 'motion', 'compensations', 'relevance', 'cameraLimits', 'setupCue']) {
      assert.ok(lesson[field]?.trim(), `${id}: missing ${field}`);
    }
    const canonical = defaultExerciseRegistry.get(id);
    assert.equal(lesson.view, view);
    assert.equal(lesson.view, canonical.recommendedCamera);
    const setup = cameraSetupProfile(canonical.id);
    if (setup) assert.equal(lesson.setupCue, setup.cue);
    assert.ok(lesson.sources.length > 0);
    for (const { label, href } of lesson.sources) {
      assert.ok(label.trim());
      assert.equal(new URL(href).protocol, 'https:');
      assert.match(new URL(href).hostname, /^(openstax\.org|(?:www|pubmed|pmc)\.ncbi\.nlm\.nih\.gov)$/);
    }
  });
}

// Registration or setup support alone must not make a movement eligible for education claims.
test('does not fall back to an approved lesson for unapproved or unknown modes', () => {
  for (const id of ['free', 'squat', 'lunge', 'constructor', 'toString', '', null, 'unknown']) {
    assert.equal(motionLessonFor?.(id), null, `Expected no lesson for ${id}`);
  }
});

// Wrong links would teach the wrong view or imply that an experimental workflow is active.
test('links each approved synthetic example without advertising a flexion demo', async () => {
  for (const [id, href] of [['shoulder_abduction', './teaching/shoulder-rom.html'],
    ['sit_to_stand', './teaching/sit-to-stand.html'], ['single_leg_balance', './teaching/balance.html']]) {
    assert.equal(motionLessonFor?.(id)?.demo?.href, href);
    assert.match(await readFile(new URL(href, new URL('../', import.meta.url)), 'utf8'), /synthetic/i);
  }
  const flexion = motionLessonFor?.('shoulder_flexion');
  assert.ok(flexion);
  assert.equal(flexion.demo, undefined);
  assert.match(flexion.cameraLimits, /no.*flexion.*demo/i);
});

test('single-leg stance limits explicitly withhold timer, sway and contact claims', () => {
  const stance = motionLessonFor?.('single_leg_balance');
  assert.ok(stance);
  assert.match(stance.setupCue, /feet.*floor.*hands.*support/i);
  assert.match(stance.cameraLimits, /cannot verify.*contact/i);
  assert.match(stance.cameraLimits, /no live.*timer.*sway/i);
});

test('front and side shoulder lessons resolve to distinct local plane diagrams with text equivalents', async () => {
  const front = motionLessonFor?.('shoulder_abduction')?.diagram;
  const side = motionLessonFor?.('shoulder_flexion')?.diagram;
  assert.match(front?.alt ?? '', /front.*side/i);
  assert.match(side?.alt ?? '', /side.*forward/i);
  assert.notEqual(front.src, side.src);
  for (const { src } of [front, side]) {
    assert.match(src, /^\.\/assets\/education\/.+\.svg$/);
    assert.match(await readFile(new URL(src, new URL('../', import.meta.url)), 'utf8'), /<svg\b/);
  }
});
