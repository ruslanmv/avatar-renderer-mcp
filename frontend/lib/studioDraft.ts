// lib/studioDraft.ts
// ---------------------------------------------------------------------------
// Keeps the studio form across the round trip to Hugging Face's sign-in page,
// so "Sign in & create" picks up exactly where the visitor left off. Stored in
// sessionStorage (this tab only) and read once. Uploaded files are kept when
// small enough; a larger one is reported so the visitor can add it again.
// ---------------------------------------------------------------------------

const KEY = 'studio_draft';
const MAX_FILE_BYTES = 1.5 * 1024 * 1024;

export interface StudioFields {
  avatar: string;
  script: string;
  audioSource: 'tts' | 'upload';
  voice: string;
  speed: number;
  qualityMode: string;
  enhancements: string[];
}

interface StoredFile {
  name: string;
  type: string;
  data: string; // data: URL
}

interface StoredDraft extends StudioFields {
  image?: StoredFile;
  audio?: StoredFile;
  imageDropped?: boolean;
  audioDropped?: boolean;
}

export interface RestoredDraft extends StudioFields {
  image: File | null;
  audio: File | null;
  /** A file was chosen but was too large to keep; ask for it again. */
  imageDropped: boolean;
  audioDropped: boolean;
}

function toDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

async function storeFile(file: File | null): Promise<StoredFile | undefined> {
  if (!file || file.size > MAX_FILE_BYTES) return undefined;
  return { name: file.name, type: file.type, data: await toDataUrl(file) };
}

async function restoreFile(f?: StoredFile): Promise<File | null> {
  if (!f) return null;
  try {
    const blob = await (await fetch(f.data)).blob();
    return new File([blob], f.name, { type: f.type || blob.type });
  } catch {
    return null;
  }
}

export async function saveDraft(fields: StudioFields, image: File | null, audio: File | null): Promise<void> {
  const draft: StoredDraft = { ...fields, image: await storeFile(image), audio: await storeFile(audio) };
  draft.imageDropped = Boolean(image && !draft.image);
  draft.audioDropped = Boolean(audio && !draft.audio);
  try {
    window.sessionStorage.setItem(KEY, JSON.stringify(draft));
  } catch {
    // Storage full: keep the text, ask for the files again.
    const { image: _i, audio: _a, ...rest } = draft;
    window.sessionStorage.setItem(
      KEY,
      JSON.stringify({ ...rest, imageDropped: Boolean(image), audioDropped: Boolean(audio) }),
    );
  }
}

/** The saved draft (removed once read), or null. */
export async function takeDraft(): Promise<RestoredDraft | null> {
  let draft: StoredDraft | null = null;
  try {
    const raw = window.sessionStorage.getItem(KEY);
    window.sessionStorage.removeItem(KEY);
    draft = raw ? (JSON.parse(raw) as StoredDraft) : null;
  } catch {
    return null;
  }
  if (!draft) return null;
  const image = await restoreFile(draft.image);
  const audio = await restoreFile(draft.audio);
  return {
    avatar: draft.avatar,
    script: draft.script,
    audioSource: draft.audioSource,
    voice: draft.voice,
    speed: draft.speed,
    qualityMode: draft.qualityMode,
    enhancements: draft.enhancements,
    image,
    audio,
    imageDropped: Boolean(draft.imageDropped || (draft.image && !image)),
    audioDropped: Boolean(draft.audioDropped || (draft.audio && !audio)),
  };
}
