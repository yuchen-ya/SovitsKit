import type { Config } from './config.js';

export interface SpeechSegment {
  text: string;
  /** A label in Config.emotionReferences. Omit to use the default reference. */
  emotion?: string;
  /** Trailing silence in milliseconds (0..10000, default 300). */
  pauseMs?: number;
}

type SpeechInput =
  | (SpeechSegment & { segments?: never })
  | { segments: SpeechSegment[]; text?: never; emotion?: never; pauseMs?: never };

export type Request = SpeechInput & {
  language?: string;
  seed?: number;
  topK?: number;
  topP?: number;
  temperature?: number;
  streaming?: boolean;
};

// Only fixed validation messages are safe to return over HTTP.
export class InvalidSpeechInput extends Error {}

type SegmentFields = { text?: unknown; emotion?: unknown; pauseMs?: unknown };

function validateSegment({ text, emotion, pauseMs }: SegmentFields, config?: Config) {
  if (typeof text !== 'string' || !text.trim()) throw new InvalidSpeechInput('text must not be empty');
  if (pauseMs !== undefined && (typeof pauseMs !== 'number' || !Number.isInteger(pauseMs) || pauseMs < 0 || pauseMs > 10000)) {
    throw new InvalidSpeechInput('pauseMs must be an integer in 0..10000');
  }
  if (emotion !== undefined) {
    if (typeof emotion !== 'string' || !emotion.trim() || (config && !Object.hasOwn(config.emotionReferences ?? {}, emotion))) {
      throw new InvalidSpeechInput('emotion must be a configured emotionReferences label');
    }
  }
}

export function validateSpeechInput(
  input: SegmentFields & { segments?: unknown },
  config?: Config,
): asserts input is SpeechInput {
  const { text, emotion, pauseMs, segments } = input;
  if (config && config.acceleration !== 'ggml-ov-native' && (segments !== undefined || emotion !== undefined || pauseMs !== undefined)) {
    throw new InvalidSpeechInput('segments, emotion and pauseMs require acceleration=ggml-ov-native');
  }
  if (segments === undefined) {
    validateSegment(input, config);
    return;
  }
  if (text !== undefined || emotion !== undefined || pauseMs !== undefined) {
    throw new InvalidSpeechInput('segments cannot be combined with input, text, emotion or pauseMs');
  }
  if (!Array.isArray(segments) || segments.length < 1 || segments.length > 128) {
    throw new InvalidSpeechInput('segments must be an array of 1..128 items');
  }
  for (const segment of segments) {
    if (!segment || typeof segment !== 'object' || Array.isArray(segment)
        || Object.keys(segment).some(key => !['text', 'emotion', 'pauseMs'].includes(key))) {
      throw new InvalidSpeechInput('Each segment must contain only text, optional emotion and optional pauseMs');
    }
    validateSegment(segment, config);
  }
}
