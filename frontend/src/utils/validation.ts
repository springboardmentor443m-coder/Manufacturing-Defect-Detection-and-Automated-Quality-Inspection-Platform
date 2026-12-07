/**
 * Client-side preflight upload & UUID validation matching backend constraints:
 * - Backend accepts PNG / JPEG only (`image/png`, `image/jpeg`, `image/jpg`)
 * - Backend enforces MAX_UPLOAD_SIZE_MB (default 15 MB) and image dimensions 16..4096
 * Note: Frontend validation improves UX only; backend remains authoritative.
 */

export const MAX_UPLOAD_SIZE_MB_DEFAULT = 15;
export const MAX_UPLOAD_SIZE_BYTES_DEFAULT = MAX_UPLOAD_SIZE_MB_DEFAULT * 1024 * 1024;
export const ALLOWED_IMAGE_MIME_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/jpg",
]);
export const ALLOWED_IMAGE_EXTENSIONS = /\.(png|jpe?g)$/i;

const UUID_REGEX =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

export interface FileValidationResult {
  valid: boolean;
  error?: string;
}

export function validateUploadFile(
  file: File | null,
  maxBytes: number = MAX_UPLOAD_SIZE_BYTES_DEFAULT
): FileValidationResult {
  if (!file) {
    return { valid: false, error: "Please select or drop a PNG or JPEG inspection image." };
  }
  if (file.size === 0) {
    return { valid: false, error: "Selected image file is empty (0 bytes)." };
  }
  if (file.size > maxBytes) {
    const maxMb = (maxBytes / (1024 * 1024)).toFixed(0);
    return {
      valid: false,
      error: `Image size exceeds the ${maxMb} MB upload limit.`,
    };
  }

  const mimeOk = file.type ? ALLOWED_IMAGE_MIME_TYPES.has(file.type.toLowerCase()) : false;
  const extOk = ALLOWED_IMAGE_EXTENSIONS.test(file.name);
  if (!mimeOk && !extOk) {
    return {
      valid: false,
      error: "Unsupported file format. Only PNG (.png) and JPEG (.jpg, .jpeg) images are accepted.",
    };
  }
  if (file.type && !mimeOk) {
    return {
      valid: false,
      error: `Unsupported MIME type '${file.type}'. Only PNG and JPEG images are accepted.`,
    };
  }

  return { valid: true };
}

export function isValidUuid(value: string): boolean {
  return UUID_REGEX.test(value.trim());
}
