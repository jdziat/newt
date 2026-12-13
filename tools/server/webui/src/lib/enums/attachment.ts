/**
 * Attachment type enum for database message extras
 */
export enum AttachmentType {
	AUDIO = 'AUDIO',
	IMAGE = 'IMAGE',
	PDF = 'PDF',
	TEXT = 'TEXT',
	// The chat's generate_video tool attaches its mp4 to the assistant message
	// that asked for it, the way IMAGE carries a rendered PNG. Rendered by
	// ChatMessageAssistant with a <video> element rather than by the thumbnail
	// list, which has no frame to show for a clip.
	VIDEO = 'VIDEO',
	LEGACY_CONTEXT = 'context' // Legacy attachment type for backward compatibility
}
