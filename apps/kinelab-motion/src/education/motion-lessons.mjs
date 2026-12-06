import { defaultExerciseRegistry } from '../exercises/exercise-registry.mjs';
import { cameraSetupProfile } from '../tracking/framing-assistant.mjs';

const shoulderMuscles = {
  label: 'OpenStax · Muscles of the shoulder girdle and upper limb',
  href: 'https://openstax.org/books/anatomy-and-physiology-2e/pages/11-5-muscles-of-the-pectoral-girdle-and-upper-limbs',
};
const shoulderElevation = {
  label: 'Ludewig & Braman (2011) · Scapular motion during arm elevation',
  href: 'https://pubmed.ncbi.nlm.nih.gov/20888284/',
};

// This allowlist describes movements, not a tracked person or approved live endpoints.
const LESSONS = {
  shoulder_abduction: {
    joints: 'The glenohumeral joint (upper arm and shoulder socket) and the shoulder blade moving over the rib cage.',
    motion: 'Active abduction: raise the arm out to the side, away from the body.',
    tissues: 'The deltoid and supraspinatus help raise the arm. The shoulder blade normally rotates upward as the arm rises.',
    plane: 'Frontal plane for this example: the arm moves out to the side as seen from the front.',
    compensations: 'Look for the trunk leaning away or the arm drifting forward. Some shoulder blade motion is normal; a visible change does not tell you its cause.',
    relevance: 'Reaching sideways, for example to place an object on a shelf to your side.',
    cameraLimits: 'A front view can show a projected arm-to-trunk angle, not isolated shoulder-joint motion. Forward drift or cropping can distort that projection. The camera cannot separate shoulder blade motion from movement at the shoulder joint.',
    sources: [shoulderMuscles, shoulderElevation],
    diagram: {
      src: './assets/education/shoulder-abduction.svg',
      alt: 'Front view: the shoulder is marked and a curved arrow shows the arm rising out to the side.',
    },
    demo: { label: 'Open the camera-free shoulder abduction lesson', href: './teaching/shoulder-rom.html' },
  },
  shoulder_flexion: {
    joints: 'The glenohumeral joint (upper arm and shoulder socket) and the shoulder blade moving over the rib cage.',
    motion: 'Active flexion: raise the arm forward and up in front of the body.',
    tissues: 'The anterior deltoid helps lift the arm forward. The shoulder blade also rotates as the arm rises.',
    plane: 'Sagittal plane for this example: the arm moves forward as seen from the side.',
    compensations: 'Look for a backward trunk lean or increased low-back arch. These are visual examples, not an explanation of why someone moves this way.',
    relevance: 'Reaching for an item on a shelf in front of you.',
    cameraLimits: 'A side view foreshortens motion that drifts sideways. An obscured elbow or trunk makes the projected arm angle unreliable. There is no approved shoulder flexion demo for measurement here.',
    sources: [{
      label: 'StatPearls · Deltoid anatomy',
      href: 'https://www.ncbi.nlm.nih.gov/sites/books/NBK537056/?report=printable',
    }, shoulderElevation],
    diagram: {
      src: './assets/education/shoulder-flexion.svg',
      alt: 'Side view: the shoulder is marked and a curved arrow shows the arm rising forward.',
    },
  },
  sit_to_stand: {
    joints: 'Hip, knee and ankle, with the trunk moving over the feet.',
    motion: 'From sitting, the trunk moves forward, the hips and knees extend to stand, then flex to return to sitting.',
    tissues: 'Hip extensors such as gluteus maximus and knee extensors such as the quadriceps contribute to rising.',
    plane: 'Sagittal is the main plane in the illustrated side view. Side-to-side shifts are not well seen from that view.',
    compensations: 'Look for pushing with the hands or repositioning the feet. Forward trunk lean is part of a typical rise; the amount alone does not indicate weakness.',
    relevance: 'Getting up from a chair and sitting back down are everyday transfers.',
    cameraLimits: 'If the chair, near-side joints or feet are obscured, part of the cycle may not be observable. The synthetic example does not measure seat contact, loading or a clinical chair-stand score.',
    sources: [{
      label: 'Schenkman et al. (1990) · Phases of a chair rise',
      href: 'https://pubmed.ncbi.nlm.nih.gov/2217543/',
    }, {
      label: 'Millington et al. (1992) · Chair-rise motion and muscle activity',
      href: 'https://pubmed.ncbi.nlm.nih.gov/1622314/',
    }],
    demo: { label: 'Open the camera-free chair-rise lesson', href: './teaching/sit-to-stand.html' },
  },
  single_leg_balance: {
    joints: 'The standing-side hip, knee and ankle. The pelvis and trunk can also change position.',
    motion: 'Shift toward one leg, briefly lift the other foot, then return it to the floor.',
    tissues: 'The standing-side gluteus medius (a hip abductor) helps keep the pelvis steady against gravity.',
    plane: 'Frontal plane for observing side-to-side shifts. Single-leg stance itself involves control in more than one plane.',
    compensations: 'Look for a visible trunk lean, a change in apparent hip height, or a hand reaching for support. None of these observations establishes weakness or fall risk.',
    relevance: 'Brief single-leg support occurs in tasks such as stepping over an obstacle.',
    cameraLimits: 'A lifted-looking ankle cannot verify foot contact, unseen hand support, loading or balance quality. There is no live stance timer or sway measurement; the synthetic lesson shows when a view becomes unusable.',
    // Stance has only the camera-free P06 example, not a live setup profile.
    setupCue: 'Illustrated setup: fixed, level front view. Keep both feet, the floor, hands and any nearby support visible.',
    sources: [{
      label: 'Lee et al. (2015) · Gluteus medius in one-leg stance',
      href: 'https://pmc.ncbi.nlm.nih.gov/articles/PMC4563323/',
    }],
    demo: { label: 'Open the camera-free single-leg stance lesson', href: './teaching/balance.html' },
  },
};

export function motionLessonFor(exerciseId) {
  if (typeof exerciseId !== 'string') return null;
  const exercise = defaultExerciseRegistry.get(exerciseId);
  if (!exercise || !Object.hasOwn(LESSONS, exercise.id)) return null;
  const setup = cameraSetupProfile(exercise.id);
  const lesson = LESSONS[exercise.id];
  return {
    ...lesson,
    id: exercise.id,
    title: exercise.name,
    view: setup?.view ?? exercise.recommendedCamera,
    setupCue: setup?.cue ?? lesson.setupCue,
  };
}
