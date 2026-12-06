import { motionLessonFor } from './motion-lessons.mjs';

const FIELDS = [
  ['Joint', 'joints'],
  ['Motion', 'motion'],
  ['Muscles and tissues', 'tissues'],
  ['Plane', 'plane'],
  ['What you might see', 'compensations'],
  ['Why it matters', 'relevance'],
  ['Camera setup for this view', 'setupCue'],
  ['Camera limitations', 'cameraLimits'],
];

function element(tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
}

function link({ label, href }) {
  const anchor = element('a', label);
  anchor.href = href;
  return anchor;
}

export function renderMotionEducation(content, fallback, exerciseId) {
  const lesson = motionLessonFor(exerciseId);
  const key = lesson?.id ?? '';
  // Keep disclosure and link focus intact on camera start/reset of the same motion.
  if (content.dataset.exercise === key) return;
  content.dataset.exercise = key;
  content.replaceChildren();
  fallback.hidden = Boolean(lesson);
  if (!lesson) return;

  content.append(element('h3', lesson.title));
  if (lesson.diagram) {
    const figure = element('figure');
    const img = element('img');
    img.src = lesson.diagram.src;
    img.alt = lesson.diagram.alt;
    img.width = 360;
    img.height = 150;
    figure.append(img, element('figcaption', 'Illustration only · not to scale or based on your camera.'));
    content.append(figure);
  }

  const facts = element('dl');
  for (const [label, field] of FIELDS) {
    const pair = element('div');
    pair.append(element('dt', label), element('dd', lesson[field]));
    facts.append(pair);
  }
  const sources = element('ul');
  for (const source of lesson.sources) {
    const item = element('li');
    item.append(link(source));
    sources.append(item);
  }
  content.append(facts, element('h4', 'Further reading'), sources);
  if (lesson.demo) content.append(link(lesson.demo));
}
