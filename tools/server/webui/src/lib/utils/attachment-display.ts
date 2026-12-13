import { AttachmentType, FileTypeCategory } from '$lib/enums';
import { getFileTypeCategory, getFileTypeCategoryByExtension, isImageFile } from '$lib/utils';

export interface AttachmentDisplayItemsOptions {
	uploadedFiles?: ChatUploadedFile[];
	attachments?: DatabaseMessageExtra[];
	/**
	 * WHICH END THE NEWEST ITEM GOES ON.
	 *
	 * The composer's pending uploads read newest-first: it is a stack you are
	 * still adding to, and the thing you just dropped should be where you are
	 * looking. An assistant message is the opposite. When an agent turn renders
	 * three times, those pictures are attempts one, two and three, and both the
	 * checklist's pips and the model's own prose read left to right; showing
	 * them reversed told the story backwards.
	 *
	 * Defaults to the historical order so no existing caller changes.
	 */
	order?: 'newest-first' | 'oldest-first';
}

/**
 * Gets the file type category from an uploaded file, checking both MIME type and extension
 */
function getUploadedFileCategory(file: ChatUploadedFile): FileTypeCategory | null {
	const categoryByMime = getFileTypeCategory(file.type);

	if (categoryByMime) {
		return categoryByMime;
	}

	return getFileTypeCategoryByExtension(file.name);
}

/**
 * Creates a unified list of display items from uploaded files and stored attachments.
 * Newest first by default; pass `order: 'oldest-first'` for a list that reads as
 * a sequence rather than a stack.
 */
export function getAttachmentDisplayItems(
	options: AttachmentDisplayItemsOptions
): ChatAttachmentDisplayItem[] {
	const { uploadedFiles = [], attachments = [], order = 'newest-first' } = options;
	const items: ChatAttachmentDisplayItem[] = [];

	// Add uploaded files (ChatForm)
	for (const file of uploadedFiles) {
		items.push({
			id: file.id,
			name: file.name,
			size: file.size,
			preview: file.preview,
			isImage: getUploadedFileCategory(file) === FileTypeCategory.IMAGE,
			uploadedFile: file,
			textContent: file.textContent
		});
	}

	// Add stored attachments (ChatMessage)
	for (const [index, attachment] of attachments.entries()) {
		// A rendered clip is NOT a thumbnail. ChatMessageAssistant plays it with
		// a <video> element; putting it in this list would add a nameless tile
		// with no preview that opens a dialog showing nothing.
		if (attachment.type === AttachmentType.VIDEO) continue;
		const isImage = isImageFile(attachment);

		items.push({
			id: `attachment-${index}`,
			name: attachment.name,
			preview: isImage && 'base64Url' in attachment ? attachment.base64Url : undefined,
			isImage,
			attachment,
			attachmentIndex: index,
			textContent: 'content' in attachment ? attachment.content : undefined
		});
	}

	return order === 'oldest-first' ? items : items.reverse();
}
